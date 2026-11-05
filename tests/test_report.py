"""The HTML report's JavaScript validator must agree with the Python battery on every embedded surface."""
import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from niftyvol import dashboard as d

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "report/index.html"
TOLS = {1e-9: "1e-9", 1e-7: "1e-7", 1e-6: "0.000001", 1e-5: "0.00001", 1e-4: "0.0001", 1e-3: "0.001", 1e-2: "0.01"}   # JS number keys


@pytest.fixture(scope="module")
def results():
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    out = subprocess.run(["node", str(ROOT / "tests/report_parity.js"), str(INDEX)], capture_output=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def banks():
    html = INDEX.read_text(encoding="utf-8")
    return json.loads(re.search(r", B=(\{.*?\});\nconst \$=", html, re.S).group(1))


def test_normal_cdf_matches_scipy(results):
    points = [-8, -3, -1, -.3, 0, .2, 1, 2.5, 6]
    np.testing.assert_allclose(results["ndtr"], ndtr(points), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("market", ["NIFTY", "SPY"])
def test_battery_parity_at_every_tolerance(results, market):
    grid = d.read_npz(d.grid_paths(ROOT, market))
    for bank in banks()[market]:
        iv = np.frombuffer(base64.b64decode(bank["b64"]), dtype=np.float64).reshape(bank["n"], len(grid["tenor_days"]), len(grid["x_grid"]))
        for tol, name in TOLS.items():
            expected = d.grid_check(iv, grid["tenor_days"], grid["x_grid"], market, tol)
            got = results[market][bank["label"]][name]
            for key, value in expected.items():
                assert got[key] == int(np.sum(value)), (market, bank["label"], tol, key)


def test_whole_page_script_parses(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    html = INDEX.read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text(html[html.index("<script>") + 8:html.rindex("</script>")], encoding="utf-8")
    subprocess.run(["node", "--check", str(script)], check=True, capture_output=True)


def test_spy_market_quotes_are_not_embedded():
    assert all(b["group"] != "control" for b in banks()["SPY"])
