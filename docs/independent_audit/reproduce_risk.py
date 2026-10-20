"""Audit harness: preserve production artifacts and distinguish three risk models.

Uses the repository's pricing/scenario functions without its mutating CLI dispatch.
Modes: archived, memoryless, history-refit, saved-history. No test-set tuning.
"""
from pathlib import Path
import sys, json, argparse, time, hashlib
import numpy as np
import torch
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'evidence'
ap=argparse.ArgumentParser()
ap.add_argument('mode',choices=['archived','memoryless','history-refit','saved-history'])
ap.add_argument('--n-scen',type=int,default=1000)
args=ap.parse_args()
mode=args.mode
src=ROOT/'scripts/run_risk_v2.py'
sys.path.insert(0,str(ROOT))
sys.argv=[str(src),'--merge'] if mode=='archived' else [str(src),'--vae', ('results/generation_v2/ExactLFM_ESSVIx2_z6_complete_fm512.pt' if mode=='memoryless' else 'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt')]
source=(ROOT/'docs/independent_audit/evidence/legacy_run_risk_v2.py').read_text(encoding='utf-8').split('\nif a.select:\n')[0]
source=source.replace('OUT = ROOT / "results" / "risk_v2"', 'OUT = ROOT / "docs/independent_audit/evidence"')
ns={'__file__':str(src),'__name__':'audit_risk_library'}
exec(compile(source,str(src),'exec'),ns)

def score(ve,real,methods,label):
    result={}
    for ib,book in enumerate(ns['BOOKS']):
        result[book]={}
        for im,m in enumerate(methods):
            result[book][m]={}
            for ia,alpha in enumerate(ns['ALPHAS']):
                v,e=ve[:,ib,im,2*ia],ve[:,ib,im,2*ia+1]
                y=real[:,ib]
                ok=np.isfinite(v)&np.isfinite(e)&np.isfinite(y)
                hits=(-y[ok]>v[ok]).astype(int)
                row={'k':int(hits.sum()),'n':int(ok.sum()),'p':ns['kupiec'](hits,1-alpha)[1], 'fz0':float(ns['fz0'](y[ok],v[ok],e[ok],alpha).mean()),'nonpositive_ES':int((e[ok]<=0).sum()),'mean_VaR':float(v[ok].mean())}
                result[book][m][str(alpha)]=row
                print(label,book,m,alpha,json.dumps(row),flush=True)
    (OUT/(label+'_scores.json')).write_text(json.dumps(result,indent=2))

if mode=='archived':
    for name,path in [('alpha_c5a5ee1',OUT/'risk_all_c5a5ee1.npz'),('beta_441868e',OUT/'risk_all_441868e.npz')]:
        b=np.load(path)
        score(b['VE'],b['REAL'],b['methods'].tolist(),name)
    sys.exit(0)

dev=ns['dev']; tr=ns['tr']; te=ns['te']; vae=ns['vae']
if mode=='memoryless':
    encoder=None
    model=ns['train_ccfm'](ns['cond']('latent',tr),ns['target']('latent',tr),6000,1.0,seed=0)
elif mode=='history-refit':
    from niftyvol.generative import CausalHistoryEncoder
    blob=torch.load(ROOT/'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt',map_location=dev,weights_only=False)
    encoder=CausalHistoryEncoder(10,64,2).to(dev)
    encoder.load_state_dict(blob['encoder']); encoder.eval()
    with torch.no_grad():
        c=torch.cat([ns['cond']('latent',tr).to(dev),encoder(ns['extract_history_batch'](tr).to(dev))],-1)
    model=ns['train_ccfm'](c,ns['target']('latent',tr),6000,1.0,seed=0)
else:
    from niftyvol.generative import CausalHistoryEncoder, CFM, Standardiser
    blob=torch.load(ROOT/'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt',map_location=dev,weights_only=False)
    encoder=CausalHistoryEncoder(10,64,2).to(dev)
    encoder.load_state_dict(blob['encoder']); encoder.eval()
    model=CFM(7,hidden=512,depth=6,cond_dim=74).to(dev)
    model.load_state_dict(blob['cfm']); model.eval()
    # Match run_exact_lfm.py's encoder preprocessing: missing IV nodes use
    # the checkpoint's training means, not retrospective calibration fills.
    clean=np.where(np.isfinite(ns['iv_mkt']),ns['iv_mkt'],ns['ymu'])
    yn=torch.as_tensor(((clean-ns['ymu'])/ns['ysd']).reshape(len(clean),-1),dtype=torch.float32,device=dev)
    with torch.no_grad():
        ns['STATE']['latent']=vae.encode(yn)[0].double().cpu().numpy()
    ns['BASE']['latent']=ns['decode']('latent',ns['STATE']['latent'])
    # Use the checkpoint's own transforms, not re-fitted evaluation transforms.
    for key,bkey in [('Fz','F_std')]:
        obj=ns[key]
        obj.mu=blob[bkey]['mu'].cpu(); obj.sd=blob[bkey]['sd'].cpu()
    for key,bkey in [('Sz','Sz'),('dSz','dSz')]:
        obj=ns[key]['latent']
        obj.mu=blob[bkey]['mu'].cpu(); obj.sd=blob[bkey]['sd'].cpu()
    ns['X_all']=ns['cond']('latent',np.arange(len(ns['dates'])))

print('MODEL_READY',mode,'device',dev,'n_scen',args.n_scen,'days',len(te),flush=True)
torch.manual_seed(0)
ve=np.empty((len(te),4,1,4))
valid=[]
for b0 in range(0,len(te),8):
    days=te[b0:b0+8]
    r,iv=ns['scenarios']('latent',model,days,args.n_scen,encoder)
    valid.extend(ns['arbitrage'].check(iv,ns['tenor_days'],ns['x_grid'])['all'].tolist())
    for j,t in enumerate(days):
        sl=slice(j*args.n_scen,(j+1)*args.n_scen)
        for ib,book in enumerate(ns['BOOKS'].values()):
            p=ns['pnl'](book,t,iv[sl],r[sl],base=ns['BASE']['latent'][t])
            ve[b0+j,ib,0]=ns['var_es'](p)
    if b0%80==0: print('PROGRESS',mode,b0+len(days),'/',len(te),flush=True)
old=np.load(ROOT/'results/risk/risk_all.npz')
assert np.array_equal(te,old['days'])
np.savez_compressed(OUT/(mode+'_forecast.npz'),days=te,VE=ve,REAL=old['REAL'],valid=np.array(valid))
score(ve,old['REAL'],[mode],mode)
print('STATIC_VALID',np.mean(valid),flush=True)
