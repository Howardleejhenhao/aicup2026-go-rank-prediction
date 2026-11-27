"""Byte-exact reproduction of the upload from the saved intermediates (CPU).

  EQ_T2_ROOT  a data root with the files of configs/sha256/task2_reproduce_inputs.sha256
The case runs scripts/reproduce.sh and checks its final OK line (the script itself checks every sha256).
"""
import os
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(script, root_var, *args):
    root = os.environ.get(root_var)
    if not root: pytest.skip(f"{root_var} not set")
    r = subprocess.run(["bash", os.path.join(REPO, "scripts", script), *args], env=dict(os.environ, AICUP_GO_ROOT=root), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_task2():
    assert "REPRO_TASK2_OK sha256 be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187" in run("reproduce.sh", "EQ_T2_ROOT")
