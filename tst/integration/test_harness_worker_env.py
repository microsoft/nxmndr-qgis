# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The matched worker rule: every worker or server in required tests runs the backend commit under test.

The dev venv's nxmndr is an editable install of another checkout (the primary backend, at the
pre-rebuild baseline), so a worker started from it runs old server code while the tests claim
to test ``--backend-root``. ``_harness_worker_env`` builds the worker environment from a
``git archive`` of that commit and ``_harness_plugin`` accepts an explicit
``NXMNDR_TEST_WORKER_PYTHON`` only when its installed nxmndr equals the commit file by file.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

import _harness_worker_env as worker_env
from _harness_plugin import WORKER_PYTHON_ENV


def _fake_python(tmp_path, nxmndr_dir):
    """An 'interpreter' whose isolated-mode nxmndr probe reports ``nxmndr_dir`` (tests verify() only)."""

    path = tmp_path / "fake-python"
    path.write_text(f"#!/bin/sh\necho {json.dumps(json.dumps(str(nxmndr_dir)))}\n")
    path.chmod(0o755)
    return str(path)


def test_session_worker_is_the_backend_commit(matched_worker, request):
    backend = request.config.getoption("--backend-root")
    head = subprocess.run(["git", "-C", backend, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert matched_worker.backend_commit == head
    assert os.environ.get(WORKER_PYTHON_ENV) == matched_worker.python
    assert worker_env.verify(matched_worker.python, matched_worker.backend_src) == ""
    versions = worker_env.worker_versions(matched_worker.python)
    assert versions["packages"]["numpy"].startswith("2."), versions  # the worker side of the NumPy split


def test_an_interpreter_with_other_nxmndr_code_is_refused(matched_worker, tmp_path, request):
    source = os.path.join(matched_worker.backend_src, "src", "nxmndr")
    same = tmp_path / "same" / "nxmndr"
    shutil.copytree(source, same)
    assert worker_env.verify(_fake_python(tmp_path, same), matched_worker.backend_src) == ""
    changed = tmp_path / "changed" / "nxmndr"
    shutil.copytree(source, changed)
    with open(changed / "server" / "server.py", "a") as fh:
        fh.write("\n# another checkout\n")
    (tmp_path / "fake-python").unlink()
    fake = _fake_python(tmp_path, changed)
    reason = worker_env.verify(fake, matched_worker.backend_src)
    assert "differs" in reason and "server/server.py" in reason, reason
    env, why = worker_env.resolve(request.config.getoption("--backend-root"),
                                  cache_root=request.config.getoption("--worker-env-cache"), explicit_python=fake)
    assert env is None and "is not the matched worker" in why, why


def test_the_dev_interpreter_is_refused_when_it_carries_another_nxmndr(matched_worker, request):
    """This interpreter (the dev venv on the development Mac) is never accepted unless it matches."""

    probe = subprocess.run([sys.executable, "-E", "-s", "-B", "-c", "import nxmndr"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("this interpreter has no nxmndr")
    if worker_env.verify(sys.executable, matched_worker.backend_src) == "":
        pytest.skip("this interpreter's nxmndr is the matched commit")
    env, why = worker_env.resolve(request.config.getoption("--backend-root"),
                                  cache_root=request.config.getoption("--worker-env-cache"),
                                  explicit_python=sys.executable)
    assert env is None and "is not the matched worker" in why, why


def test_cache_key_follows_the_backend_commit_and_the_worker_tree(tmp_path):
    tree = tmp_path / "worker"
    (tree / "nxmndr_worker").mkdir(parents=True)
    (tree / "nxmndr_worker" / "main.py").write_text("x = 1\n")
    (tree / "nxmndr_worker" / "__pycache__").mkdir()
    (tree / "nxmndr_worker" / "__pycache__" / "main.cpython-312.pyc").write_bytes(b"ignored")
    first = worker_env.tree_hash(str(tree))
    (tree / "build").mkdir()  # build output does not count
    assert worker_env.tree_hash(str(tree)) == first
    (tree / "nxmndr_worker" / "main.py").write_text("x = 2\n")
    second = worker_env.tree_hash(str(tree))
    assert second != first
    assert worker_env.cache_key("a" * 40, first) != worker_env.cache_key("a" * 40, second)
    assert worker_env.cache_key("a" * 40, first) != worker_env.cache_key("b" * 40, first)


def test_required_lane_stops_without_a_matched_worker(pytester):
    pytester.makepyfile(test_inner="def test_nothing():\n    pass\n")
    result = pytester.runpytest("-p", "_harness_plugin", "--require-prereqs")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*missing prerequisite (--require-prereqs): no --backend-root*"])


def test_unmatched_worker_variable_is_removed_so_worker_tests_cannot_use_it(pytester):
    pytester.makepyfile(test_inner=textwrap.dedent("""
        import os

        def test_env():
            assert "NXMNDR_TEST_WORKER_PYTHON" not in os.environ
    """))
    os.environ[WORKER_PYTHON_ENV] = sys.executable  # restored by the harness after this test
    result = pytester.runpytest("-p", "_harness_plugin")
    result.assert_outcomes(passed=1)
