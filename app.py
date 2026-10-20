"""Artifact-backed IVS demonstration. Run with streamlit run app.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from niftyvol import arbitrage
from niftyvol.black import black_otm,implied_vol
from niftyvol.risk import score_archive,BOOK_NAMES
from niftyvol.publication import risk_artifacts

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ArbFreeIVS | Research demonstration',layout='wide')
st.title('Arbitrage-free implied volatility surface generation')
st.caption('VJTI Computer Engineering FYP | Exact LFM with global eSSVI price mixtures')
st.info('Static construction and forecast calibration are separate properties. The historical all-book success claim was unsupported. Risk results below are retrospective and recomputed from actual forecasts.')

@st.cache_data
def load_npz(path):
    with np.load(path,allow_pickle=True) as z: return {key:np.array(z[key]) for key in z.files}

surface_path=ROOT/'data/processed/surfaces_NIFTY.npz'
axes=load_npz(str(surface_path)) if surface_path.exists() else None
tabs=st.tabs(['Surface explorer','Generation benchmark','Risk backtest','Mathematics and literature','Research paper'])
with tabs[0]:
    path=ROOT/'results/generation_v2/gen_ExactLFM_ESSVIx2_z6_complete_fm512.npz'
    if path.exists() and axes:
        bank=load_npz(str(path))['iv']; days=axes['tenor_days']; x=axes['x_grid']; tau=days/365
        i=st.slider('Stored generated surface',0,len(bank)-1,0)
        j=st.slider('Second stored surface',0,len(bank)-1,min(137,len(bank)-1))
        weight=st.slider('Shared price-mixture weight',0.,1.,.5,.05)
        kap=np.exp(x[None]*np.sqrt(tau)[:,None])
        price=weight*black_otm(kap,bank[i]*np.sqrt(tau)[:,None])+(1-weight)*black_otm(kap,bank[j]*np.sqrt(tau)[:,None])
        iv=implied_vol(price,kap,tau[:,None])
        battery=arbitrage.check(iv[None],days,x,tol=1e-7)
        st.metric('Current surface passes the numerical grid battery',str(bool(battery['all'][0])))
        st.plotly_chart(go.Figure(go.Surface(z=iv*100,x=x,y=days)).update_layout(scene=dict(xaxis_title='x = log(K/F) / sqrt(T)',yaxis_title='Days',zaxis_title='IV (%)')),width='stretch')
        st.caption('The blend occurs in option-price space with the same weight across strikes and maturities. This displays saved samples, not a newly simulated conditional forecast. The finite grid battery does not certify arbitrary interpolation.')
        tenor=st.selectbox('Smile tenor (days)',days.tolist())
        st.line_chart(pd.DataFrame({'IV (%)':iv[list(days).index(tenor)]*100},index=x))
    else: st.warning('Download the processed grid and stored generated samples to use this explorer.')
with tabs[1]:
    for market,rel,key in [('NIFTY','generation_v2/gen_results_v2.json','ExactLFM_ESSVIx3_z6_complete_fm512_3trainings'),('SPY','spy/gen_results_v2.json','SPY_ExactLFM_ESSVIx3_z6_fm512_3trainings')]:
        p=ROOT/'results'/rel
        if p.exists():
            data=json.loads(p.read_text()); result=data[key]
            st.subheader(market+' generation: recorded three-training aggregate')
            rows=[]
            for metric,value in result.items():
                if isinstance(value,dict) and 'mean_over_trainings' in value:
                    rows.append({'Metric':metric,'Mean':value['mean_over_trainings'],'Training SD':value['sd_over_trainings']})
            st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption('These are unconditional generation results, distinct from the later history risk checkpoints. NIFTY grid baselines have 94.6–97.4% whole-surface validity. The saved SPY baseline subsets have 0% under the strict 1e-7 battery; the real SPY cube has 16.6%. This is a dataset- and test-specific observation.')
with tabs[2]:
    artifacts=risk_artifacts(ROOT)
    if artifacts:
        choice=st.selectbox('Forecast artifact',[a[0] for a in artifacts])
        label,status,path,method,result=next(a for a in artifacts if a[0]==choice)
        st.write('Protocol:',status,'| Source:',str(path.relative_to(ROOT)))
        rows=[]
        for book in BOOK_NAMES:
            for level in ('0.99','0.975'):
                r=result['books'][book][level]['methods'][method]
                rows.append({'Book':book,'VaR level':level,'Exceptions':r['k'],'Days':r['n'],'Kupiec p':r['kupiec_LR_p'][1],
                             'POF not rejected (5%)':r['kupiec_LR_p'][1]>.05,'FZ0':r['fz0'],'FZ0 domain failures':r['fz0_domain_failures']})
        st.dataframe(pd.DataFrame(rows),hide_index=True)
        book=st.selectbox('Book to plot',BOOK_NAMES); ib=list(BOOK_NAMES).index(book)
        z=load_npz(str(path)); im=result['methods'].index(method)
        st.line_chart(pd.DataFrame({'Realised P&L':z['REAL'][:,ib],'Negative 99% VaR':-z['VE'][:,ib,im,0]}))
        st.caption('All statistics are recomputed from forecasts and realised P&L. POF non-rejection is not proof of a correct model. Historical protocols differ from causal refits; do not rank them as matched independent experiments. Nonpositive ES makes this FZ0 form undefined and is reported explicitly.')
    else: st.warning('No forecast artifacts are installed. Run the risk pipeline or download release artifacts.')
with tabs[3]:
    st.subheader('Proposition 2: shared convex mixtures of call prices')
    st.latex(r'c(K,T)=\sum_{m=1}^{M}\omega_m c_m(K,T),\quad \omega_m\geq0,\quad\sum_m\omega_m=1')
    st.write('Bounds, strike monotonicity, strike convexity and calendar inequalities are preserved because they are linear in prices. Components must share normalisation and the weights must be common across strikes and maturities. This is an established convexity argument applied to the global eSSVI decoder; it is not a new general theorem.')
    st.write('The implementation guarantees the analytic construction at represented maturities in exact arithmetic. Extreme parameter values and downstream interpolation require separate numerical checks. A past 10-sigma stress found two numerical failures in 200 cases.')
    st.subheader('Actual history inputs')
    st.latex(r'h_t=\operatorname{GRU}([(z_{t-\ell},r_{t-\ell},RV5_{t-\ell},RV22_{t-\ell},VIX_{t-\ell})]_{\ell=20,\ldots,0})')
    st.write('The window includes the observed day t and predicts t+1 after the close. An encoder using no future inputs does not establish causal preprocessing or absence of test-set tuning. The current risk pipeline freezes fit-only preprocessing and selects noise on pre-test validation.')
    st.markdown('Prior foundations: [SSVI](https://arxiv.org/abs/1204.0646), [global eSSVI](https://arxiv.org/abs/2204.00312), [Ning et al.](https://arxiv.org/abs/2108.04941), [Cohen et al.](https://arxiv.org/abs/2105.11053), [constrained feature reconstruction](https://arxiv.org/abs/2106.07177). The project contribution is the integrated exact decoder, latent generator and audited two-market evaluation.')
with tabs[4]:
    p=ROOT/'paper/research_paper/main.pdf'
    if p.exists(): st.download_button('Download research manuscript',p.read_bytes(),'ArbFreeIVS_research_manuscript.pdf','application/pdf')
    st.markdown('Read [README.md](https://github.com/viraj200524/FYP/blob/feature/viraj/README.md) and REPORT.md for provenance, limitations and reproduction commands. Publication still requires correct named authors and a genuinely untouched assessment; the current manuscript is a research draft.')
