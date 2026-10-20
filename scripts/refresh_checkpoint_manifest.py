"""Refresh exported checkpoint metadata without inventing missing artifacts."""
from pathlib import Path
import hashlib,json
import torch
ROOT=Path(__file__).resolve().parents[1]

def main():
    entries=[]
    for p in sorted((ROOT/'models').glob('*.pt')):
        b=torch.load(p,map_location='cpu',weights_only=False)
        entries.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                        'config':b.get('config',{}),'stored_groups':list(b),'status':'legacy_retrospective_checkpoint',
                        'evaluation_note':'History x2 trained and saved, then Kaggle evaluation crashed; not proof of risk coverage' if 'hist21' in p.name else 'Historical research checkpoint; use matching original transforms'})
    content={'schema':'arbfreeivs-checkpoint-inventory-v1','verified_existing_files':entries,
             'missing_history_x3':'No history x3 checkpoint was produced by the failed chained job. Unconditional x3 results are separate.',
             'causal_risk_bundles':'See results/verified/*/manifest.json and checkpoint.pt; never substitute legacy transforms'}
    (ROOT/'models/manifest.json').write_text(json.dumps(content,indent=2,default=str)+'\n',encoding='utf-8')
    print('Indexed',len(entries),'existing checkpoints')

if __name__=='__main__':main()
