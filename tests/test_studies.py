"""Tests: every study runs ALONE, passes its own validation checks, saves figures and tables;
the cache works; the conductor writes the LaTeX macros.   Run:  python -m pytest -q"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ["homer", "cavity", "poiseuille", "hopper"]


def run_study(name, outdir, *flags):
    script = ROOT / "studies" / f"study_{name}.py"
    return subprocess.run([sys.executable, str(script), "--outdir", str(outdir), *flags],
                          capture_output=True, text=True, cwd=outdir)


def metrics(outdir, name):
    return json.loads((Path(outdir) / "metrics" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", STUDIES)
def test_study_runs_alone_and_passes_its_checks(name, tmp_path):
    r = run_study(name, tmp_path, "--quick")
    assert r.returncode == 0, r.stdout + r.stderr
    m = metrics(tmp_path, name)
    assert m["checks"], "every study must define at least one validation check"
    failed = [c["key"] for c in m["checks"] if not c["ok"]]
    assert not failed, f"failed checks: {failed}"
    assert m["figures"]
    for f in m["figures"]:
        assert (tmp_path / "figures" / f"{f}.pdf").stat().st_size > 1000
        assert (tmp_path / "figures" / f"{f}.png").stat().st_size > 1000
    assert list((tmp_path / "tables").glob("*.csv")), "every study exports CSV tables"


def test_cache_is_reused_and_force_reruns(tmp_path):
    assert run_study("poiseuille", tmp_path, "--quick").returncode == 0
    assert metrics(tmp_path, "poiseuille")["source"] == "simulated"
    assert run_study("poiseuille", tmp_path, "--quick").returncode == 0
    assert metrics(tmp_path, "poiseuille")["source"] == "cached"
    assert run_study("poiseuille", tmp_path, "--quick", "--force").returncode == 0
    assert metrics(tmp_path, "poiseuille")["source"] == "simulated"


def test_conductor_writes_latex_macros():
    r = subprocess.run([sys.executable, str(ROOT / "pymanuflow.py"), "--quick", "--no-latex"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    res = (ROOT / "output_quick" / "generated" / "results.tex").read_text(encoding="utf-8")
    for macro in ("cavityErrU", "poisOrder", "hopperRtwo", "homerReduction"):
        assert "\\newcommand{\\" + macro + "}" in res
    assert (ROOT / "output_quick" / "generated" / "validation_table.tex").exists()
