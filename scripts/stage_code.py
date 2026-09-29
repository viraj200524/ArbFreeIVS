"""Copy the package into kaggle/code_ds (overwriting files in place) for `kaggle datasets version`."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "kaggle" / "code_ds"
DST.mkdir(parents=True, exist_ok=True)
for sub in ("niftyvol", "tests", "reference", "scripts"):
    shutil.copytree(ROOT / sub, DST / sub, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(DST / "dataset-metadata.json").write_text(json.dumps(
    {"title": "niftyvol-code", "id": "viraj24092005/niftyvol-code", "licenses": [{"name": "MIT"}]}))
print("staged", sorted(p.name for p in DST.iterdir()))
