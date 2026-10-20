from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'evidence'
sys.path.insert(0,str(ROOT))
from niftyvol import arbitrage,protocol
torch.set_num_threads(4)
old=torch.load(ROOT/'results/generation_v2/ExactLFM_ESSVIx2_z6_complete_fm512.pt',map_location='cpu',weights_only=False)
new=torch.load(ROOT/'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt',map_location='cpu',weights_only=False)
local=torch.load(ROOT/'results/generation_v2/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt',map_location='cpu',weights_only=False)
print('VAE_MEMORYLESS_EQUALS_KAGGLE',all(torch.equal(v,new['vae'][k]) for k,v in old['vae'].items()))
print('LOCAL_HISTORY_EQUALS_KAGGLE',all(torch.equal(v,new['cfm'][k]) for k,v in local['cfm'].items()))
print('FM_CFM_ALIASES_EQUAL',all(torch.equal(v,new['cfm'][k]) for k,v in new['fm'].items()))
print('ENCODER_PARAMETERS',sum(t.numel() for t in new['encoder'].values()))
print('CFM_PARAMETERS',sum(t.numel() for t in new['cfm'].values()))
print('VAE_PARAMETERS_BUFFERS',sum(t.numel() for t in new['vae'].values()))
cal=np.load(ROOT/'results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz',allow_pickle=True)
dates=cal['dates']; print('CALIB_DATES',dates.min(),dates.max(),'N',len(dates))
print('NIFTY_CALIB_BATTERY',arbitrage.summarise(arbitrage.check(cal['iv_fit'],cal['tenor_days'],cal['x_grid'])))
checks=[]
for p in sorted(ROOT.glob('results/generation_v2/gen_*.npz')):
    b=np.load(p)
    if 'iv' not in b: continue
    iv=b['iv']
    row={'path':str(p.relative_to(ROOT)),'shape':list(iv.shape),'battery':arbitrage.summarise(arbitrage.check(iv,cal['tenor_days'],cal['x_grid']))}
    checks.append(row); print(row)
spy=np.load(ROOT/'results/spy/calib_SPY_ESSVIx2_g3e-05.npz',allow_pickle=True)
real=spy['iv_mkt']; tau=spy['tenor_days']/365; x=spy['x_grid']
print('SPY_REAL',real.shape,protocol.compliance(real,tau,x))
for p in sorted(ROOT.glob('results/spy/**/*.npz')):
    if 'samples' not in p.name and not p.name.startswith('gen_'): continue
    b=np.load(p)
    if 'iv' not in b: continue
    iv=b['iv']
    if iv.ndim!=3 or iv.shape[1:]!=real.shape[1:]: continue
    row={'path':str(p.relative_to(ROOT)),'shape':list(iv.shape),'battery':protocol.compliance(iv,tau,x)}
    checks.append(row); print(row)
(OUT/'sample_batteries.json').write_text(json.dumps(checks,indent=2))
for p in [ROOT/'results/generation/gen_results.json',ROOT/'results/generation_v2/gen_results_v2.json',ROOT/'results/spy/gen_results_v2.json']:
    b=json.loads(p.read_text()); print('RESULT_FILE',p.relative_to(ROOT),'KEYS',list(b))
    for k,v in b.items():
        if isinstance(v,dict): print(k,{a:v[a] for a in ['W1','SWD','MMD','pass_all','discrete_all','recon_rmse_volpts'] if a in v})
for f in ['main.tex','main.pdf','sec_method.tex','sec_risk.tex','tab_risk.tex']:
    a=ROOT/'paper/research_paper'/f; b=ROOT.parent/'ArbFreeIVS_Survey_Overleaf/research_paper'/f
    print('OVERLEAF_EQUALS',f,b.exists() and a.read_bytes()==b.read_bytes())
from PIL import Image,ImageOps,ImageDraw
pages=[Image.open(OUT/f'paper_page_{i:02d}.png').convert('RGB') for i in range(1,11)]
canvas=Image.new('RGB',(900,5*650),'#dddddd')
for i,p in enumerate(pages):
    p.thumbnail((440,625)); canvas.paste(p,((i%2)*450,(i//2)*650))
canvas.save(OUT/'paper_contact_sheet.png')
