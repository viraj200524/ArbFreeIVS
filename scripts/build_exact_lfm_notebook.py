"""Build executable Notebook 07 from real checkpoint and forecast artifacts."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(text): cells.append(nbf.v4.new_markdown_cell(text))
def code(text): cells.append(nbf.v4.new_code_cell(text))
md('# 07 · Exact decoder and artifact-derived risk assessment\n\nThis notebook loads real weights, decodes actual surfaces, runs the price-space battery, and recomputes risk statistics from forecast arrays. The reused test period is retrospective; passing one book does not establish a four-book pass.')
code('''from pathlib import Path
import sys,json
ROOT=Path.cwd().parent if Path.cwd().name=='notebooks' else Path.cwd()
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
import matplotlib.pyplot as plt
from niftyvol.checkpoints import load_exact
from niftyvol import arbitrage
from niftyvol.risk import BOOK_NAMES
from niftyvol.publication import risk_artifacts
print('PyTorch',torch.__version__,'CUDA',torch.cuda.is_available())
''')
md('## Inspect an actual checkpoint\nThe legacy checkpoint is used only for a decoder demonstration. Its saved 40k-step flow and a separately trained risk flow are different models.')
code('''grid=np.load(ROOT/'data/processed/surfaces_NIFTY.npz',allow_pickle=True)
path=ROOT/'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt'
vae,checkpoint=load_exact(path,grid['tenor_days'],grid['x_grid'])
print('Checkpoint:',path.name)
print(json.dumps(checkpoint['config'],indent=2,default=str))
print('Stored groups:',list(checkpoint))
''')
md('## Run the decoder and arbitrage checks\nGaussian latent draws test the decoder. They are not samples from a fitted conditional transition distribution, and no compliance percentage is inserted by hand.')
code('''torch.manual_seed(0)
with torch.no_grad():
    iv=vae.decode_iv(torch.randn(100,checkpoint['config']['latent'])).cpu().numpy()
battery=arbitrage.check(iv,grid['tenor_days'],grid['x_grid'],tol=1e-7)
print('Finite decoded values:',bool(np.isfinite(iv).all()))
print('Numerical whole-surface validity:',float(np.mean(battery['all'])))
plt.plot(grid['x_grid'],iv[0,2]*100)
plt.xlabel('Scaled log moneyness');plt.ylabel('1M IV (%)');plt.show()
''')
md('## Recompute both risk confidence levels from actual forecasts\nRows include native exception counts and FZ0 domain failures. POF non-rejection does not prove full risk calibration. Historical and new causal protocols must be identified separately.')
code('''artifacts=risk_artifacts(ROOT)
rows=[]
for label,status,path,method,result in artifacts:
    for book in BOOK_NAMES:
        for level in ('0.99','0.975'):
            r=result['books'][book][level]['methods'][method]
            rows.append({'Model':label,'Protocol':status,'Book':book,'Level':level,'k':r['k'],'n':r['n'],
                         'Kupiec p':r['kupiec_LR_p'][1],'FZ0':r['fz0'],'FZ0 domain failures':r['fz0_domain_failures']})
summary=pd.DataFrame(rows)
assert not summary.empty,'Download forecast artifacts or run the risk pipeline first'
pd.set_option('display.max_rows',100)
display(summary)
''')
code('''label,status,path,method,result=artifacts[-1]
z=np.load(path,allow_pickle=True);im=result['methods'].index(method);ib=list(BOOK_NAMES).index('calendar_3M_1M')
plt.figure(figsize=(11,3));plt.plot(z['REAL'][:,ib],label='Realised P&L',alpha=.6)
plt.plot(-z['VE'][:,ib,im,0],label='Negative 99% VaR')
plt.title(label+' | '+status);plt.legend();plt.show()
''')
md('## Reproduction\nUse `arbfreeivs-risk train --out results/verified/new_memoryless` for a new validation-selected training run. Add `--cond-history --representation PATH/representation.pt` for a matched history run. `arbfreeivs-risk evaluate --checkpoint PATH/checkpoint.pt --out NEW_DIRECTORY` restores the saved flow and scalers without refitting. The output directory must be new. See the frozen protocol and README for budgets and the remaining requirement for new untouched data.')
nb=nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
path=ROOT/'notebooks/07_exact_latent_flow_matching.ipynb'
nbf.write(nb,path);print('Wrote',path)
