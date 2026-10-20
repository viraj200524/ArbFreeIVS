"""Explicit causal risk training/evaluation CLI. Historical implementation is archived in audit evidence."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from niftyvol.risk_pipeline import main

if __name__ == '__main__':
    raise SystemExit(main())
