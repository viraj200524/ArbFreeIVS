"""Generate risk tables/figures from forecasts, without manually entered results."""
from pathlib import Path
import json
import numpy as np
from .risk import score_archive,BOOK_NAMES

LABELS=('Straddle','Risk reversal','Calendar','Tail puts')


def risk_artifacts(root):
    root=Path(root); evidence=root/'docs/independent_audit/evidence'
    sources=[('Historical memoryless','historical',evidence/'risk_all_c5a5ee1.npz','exact_LFM'),
             ('Historical history refit','historical',evidence/'history-refit_forecast.npz',None),
             ('Historical saved 40k flow','historical',evidence/'saved-history_forecast.npz',None)]
    for label,method in [('Historical parameter CFM','essvi_theta_CFM'),
                         ('Historical MRS-J CFM','theta_CFM'),
                         ('Historical grid keep','grid_CFM_keep'),
                         ('Historical grid discard','grid_CFM_discard'),
                         ('Historical FHS','FHS')]:
        sources.append((label,'historical',evidence/'risk_all_c5a5ee1.npz',method))
    for name,label in [('memoryless_seed0','Causal memoryless'),('history_seed0','Causal history')]:
        p=root/'results/verified'/name/'forecasts.npz'
        if p.exists(): sources.append((label,'causal retrospective',p,None))
    return [(label,status,path,method or score_archive(path)['methods'][0],score_archive(path))
            for label,status,path,method in sources if path.exists()]


def fmt_p(p):
    """Kupiec p-value for the risk table: three decimals, '<0.001' below that."""
    return r'$<$0.001' if p<1e-3 else f'{p:.3f}'


def generate_risk_assets(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); paper=root/'paper/research_paper'; rows=[]
    artifacts=risk_artifacts(root)
    for label,status,path,method,result in artifacts:
        for ia,al in enumerate((.99,.975)):
            cells=[]; ns=set()
            for book in BOOK_NAMES:
                r=result['books'][book][str(al)]['methods'][method]
                cells.append(f"{r['k']} ({fmt_p(r['kupiec_LR_p'][1])})"); ns.add(r['n'])
            n='/'.join(str(v) for v in sorted(ns))
            rows.append(f"{label} & {100*al:g} & {n} & "+' & '.join(cells)+r' \\')
    text=[r'\begin{table*}[t]',r'\footnotesize',
          r'\caption{Artifact-derived VaR exceptions $k$ out of $n$ test days and Kupiec $p$-values (in parentheses); at 99\% a calibrated forecast expects about 5.5 exceptions in 554 days, and $p<0.05$ is a rejection. Historical rows use the archived audit protocol; causal rows use the new fit-only representation and validation-selected flow. All use the previously inspected 554-day period; these are retrospective comparisons, not independent holdout evidence. The historical saved-flow row evaluates its stored weights, while refit rows train a distinct risk flow.}',
          r'\label{tab:risk}',r'\begin{tabularx}{\textwidth}{@{}X r r rrrr@{}}',r'\toprule',
          r'\hdr Method & VaR (\%) & $n$ & Straddle & Risk reversal & Calendar & Tail puts \\',r'\midrule',
          *rows,r'\bottomrule',r'\end{tabularx}',r'\end{table*}']
    (paper/'tab_risk.tex').write_text('\n'.join(text)+'\n',encoding='utf-8')
    verdict=[]
    for label,status,path,method,result in artifacts:
        if not label.startswith('Causal '): continue
        parts=[]
        for al in (.99,.975):
            scores=[result['books'][book][str(al)]['methods'][method] for book in BOOK_NAMES]
            count=sum(s['kupiec_LR_p'][1]>.05 for s in scores)
            domain=sum(s['fz0_domain_failures'] for s in scores)
            parts.append(f"{count}/4 POF non-rejections at {100*al:g}\\% ({domain} nonpositive-ES forecasts across books)")
        meta_path=path.parent/'risk_results.json'
        numerical=''
        if meta_path.exists():
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            numerical=f" Numerical whole-surface validity: {100*meta['static_valid_rate']:.4f}\\%."
        verdict.append(label+': '+', '.join(parts)+'.'+numerical)
    summary=(r'\noindent\textbf{Repaired retrospective results.} '+' '.join(verdict)+
             ' These are unconditional-coverage checks on reused dates, not independent confirmation or full ES validation.') if verdict else 'The new causal forecast archives are not installed in this build.'
    (paper/'risk_summary.tex').write_text(summary+'\n',encoding='utf-8')
    selection=[]
    for folder,label in [('memoryless_seed0','Memoryless'),('history_seed0','History')]:
        p=root/'results/verified'/folder/'selection.json'
        if p.exists():
            b=json.loads(p.read_text())
            for noise,r in b['scores'].items():
                mark=r'$^\ast$' if float(noise)==b['selected_noise'] else ''
                selection.append(f"{label} & {noise}{mark} & {r['surface_crps']:.3f} & {r['return_crps']:.3f}"+r' \\')
    (paper/'tab_noise.tex').write_text('\n'.join([
        r'\begin{table}[t]',r'\footnotesize',r'\caption{Pre-test validation CRPS used by the causal refits. Surface units are volatility points; returns are percent. $^\ast$minimises their sum. No test-book statistic enters selection.}',
        r'\label{tab:noise}',r'\begin{tabularx}{\columnwidth}{@{}X rrr@{}}',r'\toprule',
        r'\hdr Model & Noise & Surface & Return \\',r'\midrule',*selection,
        r'\bottomrule',r'\end{tabularx}',r'\end{table}'])+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,1,figsize=(10.5,4.6),sharex=True)
    # Each panel plots the actual series belonging to each labelled artifact.
    for label,status,path,method,r in artifacts:
        if label not in ('Historical memoryless','Historical history refit','Causal memoryless','Causal history'): continue
        with np.load(path,allow_pickle=True) as z:
            im=r['methods'].index(method)
            for ax,ib in zip(axes,(0,2)):
                if label=='Historical memoryless': ax.plot(z['REAL'][:,ib],color='.8',lw=.6,label='Historical realised P&L')
                ax.plot(-z['VE'][:,ib,im,0],lw=.8,label=label)
    for ax,label in zip(axes,('Short 1M straddle','3M/1M calendar')):
        ax.set_title(label,loc='left'); ax.set_ylabel('Index points'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=6,ncol=3); axes[1].set_xlabel('Ordered eligible test origin (same historical window)')
    fig.tight_layout(); fig.savefig(paper/'figs/fig_risk.png',dpi=220); plt.close(fig)
    return len(artifacts)
