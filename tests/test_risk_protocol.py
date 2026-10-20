"""Regression checks for actual artifacts, causal boundaries and model contracts."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from niftyvol.causal import independent_calibrate,pair_splits
from niftyvol.risk import score_archive,fz0
from niftyvol.checkpoints import load_risk_bundle
from niftyvol.exact_lfm import ExactVAE
from niftyvol.essvi import ESSVI
from niftyvol.generative import CFM

ROOT=Path(__file__).resolve().parents[1]


class TestCausalRiskProtocol(unittest.TestCase):
    def test_independent_calibration_future_invariance(self):
        iv=np.full((4,2,3),.2); iv[1]*=1.2
        a=independent_calibrate(iv,[7,30],[-.2,0,.2],mix=1,steps=8)
        changed=iv.copy(); changed[2:]*=3
        b=independent_calibrate(changed,[7,30],[-.2,0,.2],mix=1,steps=8)
        np.testing.assert_array_equal(a[:2],b[:2])

    def test_split_purges_both_target_boundaries(self):
        dates=np.busday_offset('2024-01-01',np.arange(160))
        fit,val,train,test,start=pair_splits(dates,np.ones((160,4)),21,'2024-06-01')
        self.assertTrue((dates[fit+1]<np.datetime64(start)).all())
        self.assertTrue((dates[train+1]<np.datetime64('2024-06-01')).all())
        self.assertTrue((dates[test]>=np.datetime64('2024-06-01')).all())
        self.assertFalse(set(fit+1)&set(val))

    def test_fz0_reports_domain_instead_of_clipping(self):
        score,valid=fz0(np.array([-2.,-2.]),np.array([1.,1.]),np.array([2.,-1.]),.99)
        self.assertTrue(np.isfinite(score[0])); self.assertTrue(np.isnan(score[1]))
        np.testing.assert_array_equal(valid,[True,False])

    def test_real_forecast_archive_detects_failed_model(self):
        p=ROOT/'docs/independent_audit/evidence/history-refit_forecast.npz'
        if not p.exists(): self.skipTest('Historical audit archive is optional')
        result=score_archive(p)
        rows=[next(iter(result['books'][b]['0.99']['methods'].values())) for b in result['books']]
        with np.load(p) as z:
            actual=[int((-z['REAL'][:,i]>z['VE'][:,i,0,0]).sum()) for i in range(4)]
        self.assertEqual([r['k'] for r in rows],actual)
        self.assertLess(sum(r['kupiec_LR_p'][1]>.05 for r in rows),4)

    def test_score_changes_when_forecasts_change(self):
        y=np.tile(np.arange(-10.,10.)[:,None],(1,4)); ve=np.ones((20,4,1,4))*2
        a=score_archive({'VE':ve,'REAL':y,'methods':['model']})
        ve[:,:,0,0]=100
        b=score_archive({'VE':ve,'REAL':y,'methods':['model']})
        self.assertNotEqual(a['books']['calendar_3M_1M']['0.99']['methods']['model']['k'],b['books']['calendar_3M_1M']['0.99']['methods']['model']['k'])

    def test_saved_bundle_restores_exact_model_and_scalers(self):
        base=ESSVI([7/365,30/365]); k=torch.zeros(2,3,dtype=torch.float64)
        vae=ExactVAE(base,k,6,torch.zeros(6),torch.ones(6),latent=2)
        fm=CFM(3,hidden=16,depth=1,cond_dim=6)
        b={'schema':'arbfreeivs-risk-v1','vae':vae.state_dict(),'cfm':fm.state_dict(),
           'config':{'latent':2,'mix':1,'market':'nifty','cond_history':False,'hist_hidden':4,'fm_hidden':16,'fm_depth':1},
           'axes':{'tenor_days':np.array([7,30]),'x_grid':np.array([-.2,0,.2])},'scalers':{'z':{'mu':torch.tensor([[1.,2.]])}}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bundle.pt';torch.save(b,p);_,enc,loaded,blob=load_risk_bundle(p)
        self.assertIsNone(enc)
        for key,value in fm.state_dict().items(): torch.testing.assert_close(value,loaded.state_dict()[key],rtol=0,atol=0)
        torch.testing.assert_close(blob['scalers']['z']['mu'],b['scalers']['z']['mu'])


if __name__=='__main__': unittest.main()
