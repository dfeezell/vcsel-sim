"""Frozen results for every bundled template (regression guard).

The values in tests/golden/templates.json were produced by this engine with the GUI's default options. Any change
to the solver, the materials or a template that moves a result shows up here. When a change is intended (approved
physics change or template edit), regenerate with:  python tests/test_golden_templates.py
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vcsel_sim import api  # noqa: E402

EX = ROOT / "examples"
GOLD = ROOT / "tests" / "golden" / "templates.json"
KEYS = [k for k in api.SWEEP_KEYS if k != "converged"]


def _run(path):
    r = api.run_analysis(path.read_text(), "{}")
    r = json.loads(r) if isinstance(r, str) else r
    if "results" not in r:                     # e.g. a bare mirror with no active layer: freeze the message
        return {"error": str(r.get("error"))}
    res = r["results"]
    return {k: res[k] for k in KEYS if isinstance(res.get(k), (int, float))}


def _files():
    return sorted(EX.glob("*.vcsel.json"))


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name.replace(".vcsel.json", ""))
def test_template_results_unchanged(path):
    gold = json.loads(GOLD.read_text())
    assert path.name in gold, f"{path.name} has no frozen results; regenerate tests/golden/templates.json"
    got, want = _run(path), gold[path.name]
    if "error" in want:
        assert got == want
        return
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=1e-6, abs=1e-9), f"{path.name}: {k} changed from {v} to {got[k]}"


if __name__ == "__main__":
    GOLD.write_text(json.dumps({p.name: _run(p) for p in _files()}, indent=1, sort_keys=True) + "\n")
    print("wrote", GOLD)
