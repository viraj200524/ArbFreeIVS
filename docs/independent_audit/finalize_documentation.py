"""Bind documentation risk tables to independently computed evidence."""
from pathlib import Path
import json,re
HERE=Path(__file__).parent
ROOT=HERE.parents[1]
BOOKS=['short_1M_straddle','risk_reversal_1W','calendar_3M_1M','tail_put_seller']
labels={'memoryless':'Fresh memoryless, 6k refit','history-refit':'Fresh history encoder + 6k refit','saved-history':'Saved 40k history flow'}
results={mode:json.loads((HERE/'evidence'/f'{mode}_scores.json').read_text()) for mode in labels}
lines=['Fresh audit runs, **1,000 scenarios/day, n=554**. Cells show **k (Kupiec p)**; all three runs have 100% static scenario validity under the discrete battery.','', '| Run / confidence | Straddle | Reversal | Calendar | Tail |','|---|---:|---:|---:|---:|']
for mode,label in labels.items():
    for al in ['0.99','0.975']:
        vals=[results[mode][b][mode][al] for b in BOOKS]
        lines.append('| '+label+' / '+('99%' if al=='0.99' else '97.5%')+' | '+' | '.join(f"{r['k']} ({r['p']:.6g})" for r in vals)+' |')
lines+=['','Fresh **99% FZ0** values from the same runs (the code\'s clipping convention):','', '| Run | Straddle | Reversal | Calendar | Tail |','|---|---:|---:|---:|---:|']
for mode,label in labels.items():
    vals=[results[mode][b][mode]['0.99'] for b in BOOKS]
    lines.append('| '+label+' | '+' | '.join(f"{r['fz0']:.6g}" for r in vals)+' |')
counts={mode:[results[mode][b][mode]['0.99']['nonpositive_ES'] for b in BOOKS] for mode in labels}
lines+=['','FZ0 domain diagnostics: 99% nonpositive-ES forecast counts, ordered straddle/reversal/calendar/tail, are '+ '; '.join(f"**{mode}: {counts[mode]}**" for mode in labels)+'. Saved-history\'s enormous clipped scores are not ordinary valid-domain tail-score comparisons. These runs are diagnostic on an already inspected test period, not a fresh holdout.','', 'Reproduce with `python docs/independent_audit/reproduce_risk.py MODE --n-scen 1000`. Per-day forecasts are saved as `evidence/MODE_forecast.npz`; full logs and score JSONs are retained beside them.']
table='\n'.join(lines)
for p in [ROOT/'README.md',HERE/'ARBITRATION_REPORT.md']:
    txt=p.read_text(encoding='utf-8')
    if '<!-- LIVE_RISK_RESULTS -->' in txt:
        txt=txt.replace('<!-- LIVE_RISK_RESULTS -->',table)
    else:
        txt,n=re.subn(r'Fresh audit runs, \*\*1,000 scenarios/day, n=554\*\*.*?full logs and score JSONs are retained beside them\.',lambda m:table,txt,flags=re.S)
        assert n==1,(p,n)
    p.write_text(txt,encoding='utf-8')
print('Bound both documents to measured risk scores.')
