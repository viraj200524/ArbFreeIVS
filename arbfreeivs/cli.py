"""Installed command entry points with no import-time parsing/training."""
import argparse
import json
from pathlib import Path
from niftyvol.risk import score_archive


def evaluate_main(argv=None):
    p=argparse.ArgumentParser(description='Recompute risk statistics from saved forecast and realized P&L arrays')
    p.add_argument('--forecast',type=Path,required=True)
    p.add_argument('--out',type=Path,help='New JSON output; existing files are never overwritten')
    a=p.parse_args(argv); result=score_archive(a.forecast)
    text=json.dumps(result,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x',encoding='utf-8') as f: f.write(text+'\n')
    else: print(text)
    return 0


def risk_main(argv=None):
    from niftyvol.risk_pipeline import main
    return main(argv)
