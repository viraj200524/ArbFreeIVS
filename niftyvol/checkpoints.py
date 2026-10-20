"""Load matching exact-decoder weights; never substitute a freshly trained flow."""
import numpy as np
import torch
from .essvi import ESSVI
from .mixture import Mixture
from .exact_lfm import ExactVAE
from .generative import CFM,CausalHistoryEncoder


def load_exact(path, tenor_days=None, x_grid=None, device='cpu'):
    blob=torch.load(path,map_location=device,weights_only=False)
    cfg=blob['config']; axes=blob.get('axes',{})
    tenor_days=axes.get('tenor_days',tenor_days); x_grid=axes.get('x_grid',x_grid)
    if tenor_days is None or x_grid is None: raise ValueError('Checkpoint axes or explicit grid required')
    tau=np.asarray(tenor_days)/365.; x=np.asarray(x_grid)
    k=np.log(x)[None].repeat(len(tau),0) if cfg.get('market')=='spy' else x[None]*np.sqrt(tau)[:,None]
    base=ESSVI(tau); mix=cfg.get('mix',2); dec=base if mix==1 else Mixture(base,mix,level_index=base.N)
    sd=blob['vae']; vae=ExactVAE(dec,torch.tensor(k,dtype=torch.float64,device=device),len(tau)*len(x),sd['u_mean'],sd['u_std'],cfg['latent']).to(device)
    vae.load_state_dict(sd,strict=True); vae.eval()
    return vae,blob


def load_risk_bundle(path,device='cpu'):
    vae,b=load_exact(path,device=device)
    if b.get('schema')!='arbfreeivs-risk-v1':
        raise ValueError('Use a causal risk bundle; legacy checkpoints remain exploratory audit artifacts')
    cfg=b['config']; hist=cfg['cond_history']
    enc=CausalHistoryEncoder(cfg['latent']+4,cfg['hist_hidden'],2).to(device) if hist else None
    if enc: enc.load_state_dict(b['encoder']); enc.eval()
    fm=CFM(cfg['latent']+1,hidden=cfg['fm_hidden'],depth=cfg['fm_depth'],cond_dim=cfg['latent']+4+(cfg['hist_hidden'] if hist else 0)).to(device)
    fm.load_state_dict(b['cfm'],strict=True); fm.eval()
    return vae,enc,fm,b
