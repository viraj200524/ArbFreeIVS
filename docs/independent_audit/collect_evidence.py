"""Read-only inventory for the independent audit; writes only under evidence/."""
from pathlib import Path
import json, hashlib, subprocess, sys, re
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / 'evidence'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
torch.set_num_threads(4)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

inventory=[]
for p in sorted(set(ROOT.glob('models/*.pt')) | set(ROOT.glob('results/generation_v2/*.pt')) | set(ROOT.glob('results/spy/*.pt'))):
    b=torch.load(p,map_location='cpu',weights_only=False)
    row={'path':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size,'sha256':digest(p),'keys':list(b),'config':b.get('config',{})}
    for k in ['vae','fm','cfm','encoder']:
        if k in b and isinstance(b[k],dict):
            ts={n:v for n,v in b[k].items() if isinstance(v,torch.Tensor)}
            row[k]={'parameters_and_buffers':sum(v.numel() for v in ts.values()),'finite':all(bool(torch.isfinite(v).all()) for v in ts.values()),'shapes':{n:list(v.shape) for n,v in ts.items()}}
    inventory.append(row)
(OUT/'checkpoints.json').write_text(json.dumps(inventory,indent=2,default=str))
print('CHECKPOINTS', len(inventory))
for r in inventory:
    print(r['path'],r['keys'],{k:r['config'].get(k) for k in ['epochs','fm_steps','cond_history','fm_hidden','fm_depth','hist_len']})

for p in [ROOT.parent/'ArbFreeIVS_Survey_Overleaf'/'Reference paper.pdf', ROOT.parent/'ArbFreeIVS_Survey_Overleaf'/'ArbFreeIVS_Survey_preview.pdf',ROOT/'paper/research_paper/main.pdf']:
    import fitz
    d=fitz.open(p)
    name=p.stem.replace(' ','_')
    (OUT/(name+'.txt')).write_text('\n'.join(f'\nPAGE {i+1}\n'+pg.get_text() for i,pg in enumerate(d)),encoding='utf-8')
    print('PDF',p.name,'PAGES',len(d))
    if p.name=='main.pdf':
        for i in range(len(d)):
            d[i].get_pixmap(matrix=fitz.Matrix(1,1)).save(str(OUT/f'paper_page_{i+1:02d}.png'))

for ref in ['c5a5ee1','441868e']:
    raw=subprocess.check_output(['git','show',f'{ref}:results/risk_v2/risk_results.json'],cwd=ROOT)
    (OUT/f'risk_results_{ref}.json').write_bytes(raw)
    raw=subprocess.check_output(['git','show',f'{ref}:results/risk_v2/risk_all_v2.npz'],cwd=ROOT)
    (OUT/f'risk_all_{ref}.npz').write_bytes(raw)

summary={}
for p in [OUT/'risk_results_c5a5ee1.json', ROOT/'results/risk_v2/risk_results.json']:
    b=json.loads(p.read_text())
    r={book:{al:{m:{'k':round(v['n']*v['exceed_rate']),'n':v['n'],'p':v['kupiec_LR_p'][1],'fz0':v['fz0']} for m,v in d['methods'].items()} for al,d in lev.items()} for book,lev in b['books'].items()}
    summary[str(p.relative_to(ROOT))]=r
(OUT/'risk_summary.json').write_text(json.dumps(summary,indent=2))

beta=Path(r'C:\Users\viraj\.gemini\antigravity\brain\6128f36b-3701-4860-80a4-8203bb9a6e73\.system_generated\logs\transcript_full.jsonl')
terms=['task-620','task-713','0.25, 0.5, 0.75','0.846','tab_risk.tex','14/554','24/554','23/554']
found=[]
for i,line in enumerate(beta.read_text(encoding='utf-8').splitlines(),1):
    if any(t in line for t in terms):
        try: obj=json.loads(line)
        except Exception: obj=line
        found.append({'line':i,'record':obj})
(OUT/'beta_relevant_records.json').write_text(json.dumps(found,indent=2,ensure_ascii=False),encoding='utf-8')
print('BETA_MATCHES',len(found))
nb=json.loads((ROOT/'notebooks/07_exact_latent_flow_matching.ipynb').read_text(encoding='utf-8'))
(OUT/'notebook07_source.txt').write_text('\n\n'.join('CELL '+str(i)+'\n'+''.join(c.get('source',[])) for i,c in enumerate(nb['cells'])),encoding='utf-8')
print('DONE')
