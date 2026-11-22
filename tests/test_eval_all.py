"""scripts/eval_all.sh must fail loudly when an eval step crashes and must not treat a partial JSON as done."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "eval_all.sh")
# on Windows a bare "bash" may resolve to the WSL launcher; use git-bash when present
BASH = next((b for b in ("C:/Program Files/Git/usr/bin/bash.exe", "C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/usr/bin/bash.exe") if os.path.exists(b)), "bash")


def _root(tmp_path, stub_body):
    (tmp_path / "checkpoints" / "fake").mkdir(parents=True)
    (tmp_path / "checkpoints" / "fake" / "latest.pt").write_bytes(b"x")
    (tmp_path / "docs" / "results").mkdir(parents=True)
    stub = tmp_path / "stub.py"; stub.write_text(stub_body)
    return tmp_path, stub


def _run(root, stub, *names):
    env = dict(os.environ, EVAL_ROOT=str(root), PY=f"{sys.executable} {stub}", AUDIT_PY=sys.executable)
    return subprocess.run([BASH, SCRIPT, *names], capture_output=True, encoding="utf-8", errors="replace", env=env)


def test_crashed_step_fails_loudly(tmp_path):
    root, stub = _root(tmp_path, "import sys; sys.exit(3)")
    r = _run(root, stub, "fake")
    assert r.returncode != 0
    assert "FAILED" in r.stdout + r.stderr


def test_partial_json_is_rerun_not_skipped(tmp_path):
    root, stub = _root(tmp_path, "import sys; print('stub ran', sys.argv[1:3])")
    partial = {"name": "fake", "ckpt_step": 100000, "n": 10000, "ddim": {"10": {"fid": 1, "is_mean": 1, "is_std": 0}}}
    (root / "docs" / "results" / "fid_fake.json").write_text(json.dumps(partial))
    r = _run(root, stub, "fake")
    assert "fid_fake.json" not in [l for l in r.stdout.splitlines() if "skipping" in l] and "stub ran" in r.stdout
    assert "partial" in r.stdout.lower() or "incomplete" in r.stdout.lower()
