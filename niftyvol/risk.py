"""Import-safe pricing and artifact-derived risk statistics.

The four historical fixed-x books are retained. FZ0 reports its domain failures
instead of silently clipping the ES forecast into a different forecast.
"""
import math
import numpy as np
from .black import black_otm

ALPHAS = (.99, .975)
BOOK_NAMES = ('short_1M_straddle','risk_reversal_1W','calendar_3M_1M','tail_put_seller')


def books(n_tenor=6):
    return [ [(2,5,1,-1),(2,5,-1,-1)], [(0,1,-1,1),(0,8,1,-1)],
             [(4,5,1,1),(4,5,-1,1),(2,5,1,-1),(2,5,-1,-1)],
             [(i,1,-1,-1) for i in range(n_tenor)] ]


def kupiec(hit, p):
    hit = np.asarray(hit, dtype=bool); n, k = len(hit), int(hit.sum())
    if not n or not 0 < p < 1: raise ValueError('Need observations and 0<p<1')
    if k in (0,n): lr = -2*n*math.log(1-p if k == 0 else p)
    else:
        ph = k/n
        lr = 2*((n-k)*math.log((1-ph)/(1-p))+k*math.log(ph/p))
    return float(lr), math.erfc(math.sqrt(max(lr,0)/2))


def fz0(y, var, es, alpha):
    """Return unaltered FZ0 and domain mask. Only ES>0 is required here."""
    y,var,es = np.broadcast_arrays(y,var,es)
    ok = np.isfinite(y)&np.isfinite(var)&np.isfinite(es)&(es>0)
    out = np.full(y.shape, np.nan)
    q,e = -var[ok],-es[ok]
    out[ok] = -(y[ok]<=q).astype(float)*(q-y[ok])/((1-alpha)*e)+q/e+np.log(-e)-1
    return out,ok


def var_es(pnl):
    pnl = np.asarray(pnl); pnl = pnl[np.isfinite(pnl)]
    if len(pnl)<20: return [np.nan]*4
    out=[]
    for al in ALPHAS:
        q=np.quantile(pnl,1-al); out.extend([-q,-pnl[pnl<=q].mean()])
    return out


def score_archive(archive):
    """Derive every count from forecast/realized arrays, on both native/common dates."""
    z = np.load(archive, allow_pickle=False) if not isinstance(archive,dict) else archive
    ve,y = np.asarray(z['VE']),np.asarray(z['REAL'])
    names = [str(x) for x in z['methods']] if 'methods' in z else [f'method_{i}' for i in range(ve.shape[2])]
    if ve.shape[:2] != y.shape or ve.shape[-1]!=4 or len(names)!=ve.shape[2]:
        raise ValueError('Inconsistent VE/REAL/method axes')
    result={'n_test_days':len(y),'methods':names,'books':{}}
    for ib,book in enumerate(BOOK_NAMES):
        result['books'][book]={}
        for ia,al in enumerate(ALPHAS):
            rows={}; valid=np.isfinite(ve[:,ib,:,2*ia])&np.isfinite(ve[:,ib,:,2*ia+1])&np.isfinite(y[:,ib,None])
            common=valid.all(1)
            for im,name in enumerate(names):
                ok=valid[:,im]; v,e=ve[:,ib,im,2*ia],ve[:,ib,im,2*ia+1]
                hit=-y[ok,ib]>v[ok]; common_hit=-y[common,ib]>v[common]
                loss,domain=fz0(y[:,ib],v,e,al)
                rows[name]={'k':int(hit.sum()),'n':int(ok.sum()),'exceed_rate':float(hit.mean()) if len(hit) else None,
                            'kupiec_LR_p':list(kupiec(hit,1-al)) if len(hit) else [None,None],
                            'fz0':float(loss[ok].mean()) if ok.any() and domain[ok].all() else None,
                            'fz0_domain_failures':int((ok&~domain).sum()),
                            'n_common':int(common.sum()),'k_common':int(common_hit.sum()),
                            'kupiec_common':list(kupiec(common_hit,1-al)) if len(common_hit) else [None,None]}
            result['books'][book][str(al)]={'methods':rows}
    return result


class BookPricer:
    """Historical grid interpolation convention; not a continuum validity guarantee."""
    def __init__(self, tenor_days, x_grid, spots, dates, market_iv):
        self.tau=np.asarray(tenor_days)/365.; self.x=np.asarray(x_grid)
        self.spots,self.market=spots,market_iv
        self.gaps=np.diff(np.asarray(dates).astype('datetime64[D]')).astype(int)

    def interp(self,iv,tq,kq):
        kq=np.atleast_1d(kq); n=max(len(iv),len(kq)); iv=np.broadcast_to(iv,(n,)+iv.shape[1:]); kq=np.broadcast_to(kq,(n,))
        xq=np.clip(kq/np.sqrt(tq),self.x[0],self.x[-1]); j=np.clip(np.searchsorted(self.x,xq)-1,0,len(self.x)-2)
        wx=(xq-self.x[j])/(self.x[j+1]-self.x[j]); row=np.arange(n)
        w=(iv[row,:,j]*(1-wx[:,None])+iv[row,:,j+1]*wx[:,None])**2*self.tau
        if tq<=self.tau[0]: wq=w[:,0]*tq/self.tau[0]
        else:
            i=min(np.searchsorted(self.tau,tq)-1,len(self.tau)-2); a=min((tq-self.tau[i])/(self.tau[i+1]-self.tau[i]),1.)
            wq=w[:,i]*(1-a)+w[:,i+1]*a
        return np.sqrt(np.maximum(wq,1e-10)/tq)

    def value(self,book,iv,spot,strikes,tenors):
        out=0.
        for (ti,xi,typ,q),strike,tq in zip(book,strikes,tenors):
            f=spot*np.exp(.05*self.tau[ti]); sig=self.interp(iv,tq,np.log(strike/f)); kap=np.broadcast_to(strike/f,sig.shape)
            otm=black_otm(kap,sig*np.sqrt(tq))*f; call=np.where(kap>=1,otm,otm+f-strike)
            out=out+q*(call if typ>0 else call-f+strike)
        return out

    def pnl(self,book,t,iv,returns,base=None):
        spot=self.spots[t]; strikes=[spot*np.exp(.05*self.tau[i]+self.x[j]*np.sqrt(self.tau[i])) for i,j,_,_ in book]
        tenors=self.tau[[leg[0] for leg in book]]
        v0=self.value(book,(self.market[t] if base is None else base)[None],np.array([spot]),strikes,tenors)[0]
        return self.value(book,iv,spot*np.exp(returns),strikes,np.maximum(tenors-max(self.gaps[t],1)/365.,1/365.))-v0
