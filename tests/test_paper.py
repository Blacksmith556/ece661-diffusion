"""paper/make_tables.py and paper/check_numbers.py: tables come from the JSONs, prose numbers are checked against them."""
import json, os, subprocess, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
import make_tables, check_numbers  # noqa: E402

RESULTS = os.path.join(ROOT, "docs", "results")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(RESULTS, "fid_v_cosine.json")), reason="no results")


def test_main_table_bolds_best_per_column_and_has_six_study_rows():
    tex = make_tables.main_table()
    rows = [l for l in tex.splitlines() if l.startswith(r"\texttt{")]
    assert len(rows) == 6 and "cfg" not in tex and "vweight" not in tex
    fid = {n: json.load(open(os.path.join(RESULTS, f"fid_{n}.json"))) for n in make_tables.STUDY}
    best100 = min(fid.values(), key=lambda d: d["ddim"]["100"]["fid"])
    row = [r for r in rows if best100["name"].replace("_", r"\_") in r][0]
    assert r"\textbf{%.2f}" % best100["ddim"]["100"]["fid"] in row
    assert tex.count(r"\textbf{") == 8  # 4 FID columns + 4 IS columns, one bold each


def test_ablation_table_rows():
    tex = make_tables.ablation_table()
    assert tex.count("eps\\_cosine") == 1 and tex.count("v\\_cosine") == 1  # multirow labels
    assert "trailing" in tex and "t=980" in tex and "t=999" in tex


def test_known_numbers_cover_results_and_derived_values():
    known = make_tables.known_numbers()
    assert any(abs(v - 11.85) < 0.01 for v in known["results"])
    assert "cosine_alpha_999" in known["derived"]


def test_check_numbers_flags_unknown_decimal(tmp_path):
    known = make_tables.known_numbers()
    tex = tmp_path / "s.tex"
    tex.write_text(r"FID-10k is 11.85 at 100 steps and $1.8\times10^{4}$ at t=999, but 42.42 is made up.", encoding="utf-8")
    bad = check_numbers.check_file(str(tex), known)
    assert [b[1] for b in bad] == ["42.42"]


def test_check_numbers_cli_passes_on_the_real_sections():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "paper", "check_numbers.py")], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
