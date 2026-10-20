"""Causal, validation-selected risk training and explicit saved-bundle evaluation.

Existing test data has been inspected before: all evaluations of that window are
labelled retrospective. A new untouched holdout is an external research milestone.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from .causal import pair_splits,independent_calibrate
from .checkpoints import load_exact,load_risk_bundle
from .essvi import ESSVI
from .mixture import Mixture
from .exact_lfm import ExactVAE
from .generative import CFM,CausalHistoryEncoder,Standardiser
from . import arbitrage
from .risk import BookPricer,books,BOOK_NAMES,var_es,score_archive


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,content):
    Path(path).write_text(json.dumps(content,indent=2,allow_nan=False,default=str),encoding='utf-8')


def load_data(root):
    surface=Path(root)/'data/processed/surfaces_NIFTY.npz'
    feature=Path(root)/'data/processed/features_NIFTY.parquet'
    z=np.load(surface,allow_pickle=True)
    keep=np.isfinite(z['iv']).sum((1,2))>=45
    iv,dates=z['iv'][keep],z['dates'][keep]
    frame=pd.read_parquet(feature).set_index('date').reindex(pd.to_datetime(dates))
    factors=frame[['ret','rv5','rv22','vix']].to_numpy(float)
    return {'iv':iv,'dates':dates,'tenor_days':z['tenor_days'],'x_grid':z['x_grid'],
            'F':factors,'spot':frame['spot'].to_numpy(float),
            'input_hashes':{'surfaces':sha(surface),'features':sha(feature)}}


def representation(data,fit,cutoff,args,out,device):
    if args.representation:
        vae,b=load_exact(args.representation,device=device)
        if b.get('schema')!='arbfreeivs-representation-v1' or np.datetime64(b['representation_train_end'])>=np.datetime64(cutoff):
            raise ValueError('Representation must have audited training dates strictly before validation')
        if b['input_hashes']!=data['input_hashes']: raise ValueError('Representation/data hashes differ')
        if (b['config']['mix'],b['config']['latent'])!=(args.mix,args.latent):
            raise ValueError('Requested mixture/latent architecture differs from the shared representation')
        return vae,b
    # Only this prefix is read by calibration, standardisation and VAE training.
    ix=np.where(np.asarray(data['dates']).astype('datetime64[D]')<np.datetime64(cutoff))[0]
    iv=data['iv'][ix]; mu=np.nanmean(iv,0); sd=np.maximum(np.nanstd(iv,0),1e-6)
    print('Independent calibration of representation-fit dates:',len(ix),flush=True)
    u=independent_calibrate(iv,data['tenor_days'],data['x_grid'],args.mix,args.calibration_steps,device)
    # Pricing inversion uses many small kernels: the profiled CPU is faster here.
    # Calibration, flows and forecast decoding still use the requested main device.
    vae_device=args.vae_device
    base=ESSVI(data['tenor_days']/365.)
    decoder=base if args.mix==1 else Mixture(base,args.mix,level_index=base.N)
    k=torch.tensor(data['x_grid'][None]*np.sqrt(data['tenor_days']/365.)[:,None],dtype=torch.float64,device=vae_device)
    ut=torch.tensor(u,dtype=torch.float32,device=vae_device)
    vae=ExactVAE(decoder,k,iv.shape[1]*iv.shape[2],ut.mean(0),ut.std(0).clamp(min=1e-3),args.latent).to(vae_device)
    clean=np.where(np.isfinite(iv),iv,mu)
    yn=torch.tensor(((clean-mu)/sd).reshape(len(iv),-1),dtype=torch.float32,device=vae_device)
    target=torch.tensor(clean,dtype=torch.float64,device=vae_device); mask=torch.tensor(np.isfinite(iv),device=vae_device)
    opt=torch.optim.Adam(vae.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    scale=torch.tensor(sd,dtype=torch.float64,device=vae_device)
    for ep in range(args.epochs):
        perm=torch.randperm(len(iv),device=vae_device); losses=[]
        for start in range(0,len(iv),64):
            b=perm[start:start+64]
            loss,_,_=vae.loss(yn[b],target[b],mask[b],None,scale,beta=.01*min(1,(ep+1)/200))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(vae.parameters(),5); opt.step(); losses.append(loss.item())
        schedule.step()
        if (ep+1)%100==0 or ep==0: print('VAE epoch',ep+1,'loss',float(np.mean(losses)),flush=True)
    vae.eval()
    b={'schema':'arbfreeivs-representation-v1','vae':vae.state_dict(),'config':{'latent':args.latent,'mix':args.mix,'market':'nifty'},
       'axes':{k:data[k] for k in ['tenor_days','x_grid']},'y_stats':{'mu':mu,'sd':sd},
       'representation_train_end':str(data['dates'][ix[-1]])[:10], 'input_hashes':data['input_hashes'],
       'calibration_policy':'independent_day_no_temporal_penalty','anchor_weight':0.,'epochs':args.epochs,'seed':args.seed,
       'vae_device':vae_device,'calibration_device':device}
    torch.save(b,out/'representation.pt')
    vae.to(device); vae.k=vae.k.to(device)
    return vae,b


def tensors(data,vae,b,fit,device,scalers=None):
    mu,sd=np.asarray(b['y_stats']['mu']),np.asarray(b['y_stats']['sd'])
    clean=np.where(np.isfinite(data['iv']),data['iv'],mu)
    yn=torch.tensor(((clean-mu)/sd).reshape(len(clean),-1),dtype=torch.float32,device=device)
    with torch.no_grad(): z=vae.encode(yn)[0].cpu()
    f=torch.tensor(data['F'],dtype=torch.float32)
    dz=z[1:]-z[:-1]
    if scalers is None:
        scalers={}
        for key,value in [('z',z[fit]),('f',f[fit]),('dz',dz[fit])]:
            obj=Standardiser(value); scalers[key]={'mu':obj.mu,'sd':obj.sd}
    def norm(x,key): return (x-scalers[key]['mu'].cpu())/scalers[key]['sd'].cpu()
    x=torch.cat([norm(z,'z'),norm(f,'f')],1)
    targets=torch.cat([f[1:,:1]/.01,norm(dz,'dz')],1)
    return z,x,targets,clean,scalers


def train_flow(x,targets,idx,args,noise,device):
    torch.manual_seed(args.seed)
    enc=CausalHistoryEncoder(args.latent+4,args.hist_hidden,2).to(device) if args.cond_history else None
    fm=CFM(args.latent+1,hidden=args.fm_hidden,depth=args.fm_depth,cond_dim=args.latent+4+(args.hist_hidden if enc else 0)).to(device)
    static=x[idx].to(device); y=targets[idx].to(device)
    history=torch.stack([x[t-args.hist_len+1:t+1] for t in idx]).to(device) if enc else None
    params=list(fm.parameters())+(list(enc.parameters()) if enc else [])
    ema=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0005,total_steps=args.cfm_steps,pct_start=.05)
    for step in range(args.cfm_steps):
        j=torch.randint(len(idx),(256,),device=device)
        c=torch.cat([static[j],enc(history[j])],1) if enc else static[j]
        loss=fm.loss(y[j],c+noise*torch.randn_like(c))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1); opt.step(); schedule.step()
        with torch.no_grad():
            for e,p in zip(ema,params): e.mul_(.999).add_(p,alpha=.001)
    with torch.no_grad():
        for e,p in zip(ema,params): p.copy_(e)
    fm.eval()
    if enc: enc.eval()
    return enc,fm


@torch.no_grad()
def draw(vae,enc,fm,z,x,days,scalers,ns,history,device,steps=32):
    c=x[days].to(device)
    if enc:
        h=torch.stack([x[t-history+1:t+1] for t in days]).to(device)
        c=torch.cat([c,enc(h)],1)
    raw=fm.sample(len(days)*ns,c=c.repeat_interleave(ns,0),steps=steps,device=device).cpu()
    delta=raw[:,1:]*scalers['dz']['sd'].cpu()+scalers['dz']['mu'].cpu()
    latent=z[days].repeat_interleave(ns,0)+delta
    surfaces=[]
    for i in range(0,len(latent),1000): surfaces.append(vae.decode_iv(latent[i:i+1000].to(device)).cpu().numpy())
    return raw[:,0].numpy()*.01,np.concatenate(surfaces)


def crps(samples,y):
    half=samples.shape[1]//2
    return float(np.nanmean(np.abs(samples-y[:,None]).mean(1)-.5*np.abs(samples[:,:half]-samples[:,half:2*half]).mean(1)))


def evaluate_bundle(vae,enc,fm,b,data,days,out,args,device):
    z,x,_,clean,scalers=tensors(data,vae,b,np.array([0]),device,b['scalers'])
    pricer=BookPricer(data['tenor_days'],data['x_grid'],data['spot'],data['dates'],clean)
    positions=books(len(data['tenor_days'])); ve=np.empty((len(days),4,1,4)); real=np.empty((len(days),4)); rates=[]
    for start in range(0,len(days),args.day_batch):
        batch=days[start:start+args.day_batch]
        torch.manual_seed(args.sample_seed+int(batch[0]))
        r,iv=draw(vae,enc,fm,z,x,batch,scalers,args.n_scen,b['config']['hist_len'],device,args.ode_steps)
        with torch.no_grad(): base=vae.decode_iv(z[batch].to(device)).cpu().numpy()
        valid=arbitrage.check(iv,data['tenor_days'],data['x_grid'])['all']
        rates.append((int(valid.sum()),len(valid)))
        for j,t in enumerate(batch):
            sl=slice(j*args.n_scen,(j+1)*args.n_scen)
            for ib,book in enumerate(positions):
                ve[start+j,ib,0]=var_es(pricer.pnl(book,t,iv[sl],r[sl],base[j]))
                real[start+j,ib]=pricer.pnl(book,t,clean[t+1:t+2],data['F'][t+1:t+2,0])[0]
        if start%80==0: print('Forecast',start+len(batch),'/',len(days),flush=True)
    label='history_refit_causal' if enc else 'memoryless_refit_causal'
    np.savez_compressed(out/'forecasts.npz',VE=ve,REAL=real,days=days,dates=data['dates'][days],methods=np.array([label]),
                        tenor_days=data['tenor_days'],x_grid=data['x_grid'])
    result=score_archive(out/'forecasts.npz')
    result.update({'schema':'arbfreeivs-risk-results-v1','evaluation_status':'retrospective_reused_holdout',
                   'static_valid_rate':sum(k for k,n in rates)/sum(n for k,n in rates),'checkpoint_sha256':sha(args.checkpoint),
                   'forecast_sha256':sha(out/'forecasts.npz'),'input_hashes':data['input_hashes'],
                   'protocol':b['protocol'],'sampling':{'n_scen':args.n_scen,'seed':args.sample_seed,'day_batch':args.day_batch,'ode_steps':args.ode_steps}})
    write_json(out/'risk_results.json',result)
    for book in BOOK_NAMES:
        row=result['books'][book]['0.99']['methods'][label]
        print(book,'99%:',row,flush=True)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['train','evaluate']:
        p=sub.add_parser(name); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--out',type=Path,required=True)
        p.add_argument('--n-scen',type=int,default=1000); p.add_argument('--sample-seed',type=int,default=100)
        p.add_argument('--day-batch',type=int,default=8); p.add_argument('--ode-steps',type=int,default=32)
        p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--test-start',default='2024-07-01')
        p.add_argument('--max-days',type=int,default=0,help='Smoke test only; labels/results record the actual size')
    p=sub.choices['train']
    p.add_argument('--representation',type=Path); p.add_argument('--epochs',type=int,default=1200)
    p.add_argument('--vae-device',default='cpu',help='Representation VAE training device (profiled CPU default); flows/evaluation use --device')
    p.add_argument('--calibration-steps',type=int,default=1500); p.add_argument('--cfm-steps',type=int,default=6000)
    p.add_argument('--mix',type=int,default=2); p.add_argument('--latent',type=int,default=6)
    p.add_argument('--fm-hidden',type=int,default=256); p.add_argument('--fm-depth',type=int,default=3)
    p.add_argument('--cond-history',action='store_true'); p.add_argument('--hist-hidden',type=int,default=64)
    p.add_argument('--hist-len',type=int,default=21); p.add_argument('--noise-grid',default='0.5,1.0,1.5')
    p.add_argument('--seed',type=int,default=0); p.add_argument('--validation-scenarios',type=int,default=100)
    sub.choices['evaluate'].add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.n_scen<20 or args.day_batch<1 or args.ode_steps<1 or args.max_days<0: parser.error('Invalid scenario/batch/ODE budget')
    torch.set_num_threads(4)
    if args.out.exists(): parser.error('Output already exists; choose a new run directory')
    if args.command=='train' and (args.epochs<1 or args.cfm_steps<20 or args.calibration_steps<1 or args.validation_scenarios<20):
        parser.error('Invalid training budget')
    args.out.mkdir(parents=True); device=args.device; data=load_data(args.root)
    if args.command=='evaluate':
        vae,enc,fm,b=load_risk_bundle(args.checkpoint,device)
        if data['input_hashes']!=b['input_hashes']: raise ValueError('Evaluation data differs from locked checkpoint inputs')
        args.test_start=b['protocol']['test_start']
        _,_,_,days,_=pair_splits(data['dates'],data['F'],b['config']['hist_len'],args.test_start)
    else:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        fit,val,train,days,cutoff=pair_splits(data['dates'],data['F'],args.hist_len,args.test_start)
        print('Pairs fit/validation/train/test:',*[len(i) for i in [fit,val,train,days]],'validation starts',cutoff,flush=True)
        vae,b=representation(data,fit,cutoff,args,args.out,device)
        z,x,target,_,scalers=tensors(data,vae,b,fit,device)
        selection={}
        grid=[float(n) for n in args.noise_grid.split(',')]
        if not grid or any(n<0 or not np.isfinite(n) for n in grid): raise ValueError('Invalid noise grid')
        for noise in grid:
            enc,fm=train_flow(x,target,fit,args,noise,device)
            torch.manual_seed(args.sample_seed)
            r,iv=draw(vae,enc,fm,z,x,val,scalers,args.validation_scenarios,args.hist_len,device,args.ode_steps)
            surface=crps(iv.reshape(len(val),args.validation_scenarios,-1)*100,data['iv'][val+1].reshape(len(val),-1)*100)
            returns=crps(r.reshape(len(val),args.validation_scenarios,1)*100,data['F'][val+1,:1]*100)
            selection[str(noise)]={'surface_crps':surface,'return_crps':returns,'score':surface+returns}
            print('Validation noise',noise,selection[str(noise)],flush=True)
        best=float(min(selection,key=lambda s:selection[s]['score']))
        write_json(args.out/'selection.json',{'selected_noise':best,'scores':selection,'validation_start':cutoff,'test_start':args.test_start})
        print('Frozen noise',best,'refitting on pre-test training pairs',flush=True)
        enc,fm=train_flow(x,target,train,args,best,device)
        config={'latent':args.latent,'mix':args.mix,'market':'nifty','fm_hidden':args.fm_hidden,'fm_depth':args.fm_depth,
                'cond_history':args.cond_history,'hist_len':args.hist_len,'hist_hidden':args.hist_hidden}
        b.update({'schema':'arbfreeivs-risk-v1','config':config,'cfm':fm.state_dict(),'encoder':enc.state_dict() if enc else None,
                  'scalers':scalers,'input_hashes':data['input_hashes'],
                  'protocol':{'test_start':args.test_start,'validation_start':cutoff,'representation_train_end':b['representation_train_end'],
                              'fit_target_end':str(data['dates'][fit[-1]+1])[:10],'train_target_end':str(data['dates'][train[-1]+1])[:10],
                              'noise_selection':'pretest_validation_surface_and_return_CRPS','selected_noise':best,
                              'state_policy':'observed_IV_with_fit_mean_fill','calibration_policy':'independent_training_dates_only',
                              'new_untouched_holdout_available':False},
                  'training':{'seed':args.seed,'steps':args.cfm_steps,'noise_grid':grid,'selection':selection}})
        args.checkpoint=args.out/'checkpoint.pt'; torch.save(b,args.checkpoint)
    if args.max_days: days=days[:args.max_days]
    result=evaluate_bundle(vae,enc,fm,b,data,days,args.out,args,device)
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.root,text=True).strip()
    except (OSError,subprocess.SubprocessError): commit=None
    write_json(args.out/'manifest.json',{'source_commit':commit,'source_dirty':True,'python':platform.python_version(),
               'torch':torch.__version__,'numpy':np.__version__,'device':device,'checkpoint_sha256':sha(args.checkpoint),
               'source_hashes':{f:sha(Path(__file__).parent/f) for f in ['risk.py','risk_pipeline.py','causal.py','checkpoints.py','exact_lfm.py','generative.py']},
               'input_hashes':data['input_hashes'],'evaluation_status':result['evaluation_status'],'arguments':vars(args)})
    return 0


if __name__=='__main__': raise SystemExit(main())
