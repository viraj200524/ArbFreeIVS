"""Local path adapter for the two original Kaggle-only Phase 1 scripts.

Only replaces their input-file finder; model/training/evaluation code is unchanged.
Example: python docs/independent_audit/run_legacy_local.py run_calibration --quick --out results/local_calibration
"""
from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2]
if len(sys.argv)<2 or sys.argv[1] not in ['run_calibration','run_generative']:
    raise SystemExit('Choose run_calibration or run_generative, followed by its original CLI options.')
name=sys.argv.pop(1)
p=ROOT/'scripts'/(name+'.py')
replacement='''def find(pattern):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    leaf = pattern.rsplit('/', 1)[-1]
    if pattern.endswith('niftyvol/models.py'):
        result = root / 'niftyvol/models.py'
    elif leaf == 'surfaces_NIFTY.npz':
        result = root / 'data/processed' / leaf
    else:
        result = root / 'results/calibration' / leaf
    if not result.exists():
        raise FileNotFoundError(result)
    return str(result)

'''
source=p.read_text(encoding='utf-8')
source,n=re.subn(r'def find\(pattern\):.*?(?=ap = argparse.ArgumentParser\(\))',lambda m:replacement,source,count=1,flags=re.S)
assert n==1
sys.argv[0]=str(p)
exec(compile(source,str(p),'exec'),{'__file__':str(p),'__name__':'__main__'})
