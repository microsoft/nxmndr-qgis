# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The remote_test_utils.test_server collection trap (plan r2 item 23).

Each test runs an inner pytest session (pytester) against a stand-in for the backend's
``tst/integration/remote_test_utils.py``, whose ``test_server`` here raises if it ever runs.
"""

REMOTE_TEST_UTILS = """
def test_server(port=0):
    raise AssertionError("remote_test_utils.test_server ran as a test")
"""


def test_trap_is_real_without_the_guard(pytester):
    pytester.makepyfile(remote_test_utils=REMOTE_TEST_UTILS)
    pytester.makepyfile(
        test_uses_backend="""
        from remote_test_utils import test_server

        def test_something():
            assert callable(test_server)
        """
    )
    result = pytester.runpytest()
    # pytest collects the imported helper and runs it as a test.
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*remote_test_utils.test_server ran as a test*"])


def test_direct_import_is_a_collection_error_with_the_fix(pytester):
    pytester.makepyfile(remote_test_utils=REMOTE_TEST_UTILS)
    pytester.makepyfile(
        test_uses_backend="""
        from remote_test_utils import test_server

        def test_something():
            assert callable(test_server)
        """
    )
    result = pytester.runpytest("-p", "_harness_plugin")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*backend helper named like a test*import remote_test_utils as rtu*"])
    assert "ran as a test" not in result.stdout.str()


def test_module_import_with_alias_is_not_collected(pytester):
    pytester.makepyfile(remote_test_utils=REMOTE_TEST_UTILS)
    pytester.makepyfile(
        test_uses_backend="""
        import remote_test_utils as rtu

        start_backend_server = rtu.test_server

        def test_something():
            assert callable(start_backend_server)
        """
    )
    result = pytester.runpytest("-p", "_harness_plugin")
    result.assert_outcomes(passed=1)


def test_the_backend_helper_is_start_test_server_and_nothing_is_test_named(request):
    """backend follow-up [3]: the retarget the guard's message names exists in the matched backend."""

    import ast
    import os

    import pytest

    backend = request.config.getoption("--backend-root")
    path = os.path.join(backend or "", "tst", "integration", "remote_test_utils.py")
    if not backend or not os.path.isfile(path):
        pytest.skip("pass --backend-root <backend>/nxmndr to check remote_test_utils")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), path)
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "start_test_server" in functions
    assert not [name for name in functions if name.startswith("test")]

