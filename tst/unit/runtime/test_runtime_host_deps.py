# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""host_deps must supplement QGIS's Python, never override it.

Adopted from branch rebuild/host-deps (9e79eff, tst/unit/test_host_deps.py) and
converted from pytest to unittest so it also runs under QGIS's own Python, which
ships no pytest. Same cases.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

from _runtime_support import SRC  # noqa: F401  (puts src/ on sys.path)

import host_deps


class HostDepsTest(unittest.TestCase):
    def setUp(self):
        self._path = mock.patch.object(sys, "path", list(sys.path))
        self._path.start()
        self.addCleanup(self._path.stop)
        env = {k: v for k, v in os.environ.items() if k != host_deps.ENV_OVERRIDE}
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, self.tmp)

    def test_abi_tag_names_interpreter_and_platform(self):
        self.assertEqual(host_deps.abi_tag(), f"{sys.implementation.cache_tag}-{sys.platform}")

    def test_override_env_var_wins(self):
        os.environ[host_deps.ENV_OVERRIDE] = self.tmp
        self.assertEqual(host_deps.host_deps_dir(), self.tmp)

    def test_default_dir_is_outside_python_search_path(self):
        d = host_deps.host_deps_dir()
        self.assertTrue(d.endswith(host_deps.abi_tag()))
        self.assertNotIn("site-packages", d)  # never ~/.local/lib/pythonX/site-packages

    def test_missing_dir_is_not_an_error(self):
        os.environ[host_deps.ENV_OVERRIDE] = os.path.join(self.tmp, "absent")
        before = list(sys.path)
        self.assertIs(host_deps.activate(), False)
        self.assertEqual(sys.path, before)

    def test_activate_appends_never_prepends(self):
        os.environ[host_deps.ENV_OVERRIDE] = self.tmp
        first = sys.path[0]
        self.assertIs(host_deps.activate(), True)
        self.assertEqual(sys.path[-1], self.tmp)  # host packages keep priority
        self.assertEqual(sys.path[0], first)

    def test_activate_is_idempotent(self):
        os.environ[host_deps.ENV_OVERRIDE] = self.tmp
        host_deps.activate()
        host_deps.activate()
        self.assertEqual(sys.path.count(self.tmp), 1)

    def test_status_reports_without_importing(self):
        os.environ[host_deps.ENV_OVERRIDE] = self.tmp
        report = host_deps.status()
        self.assertEqual(report["dir"], self.tmp)
        self.assertIs(report["dir_exists"], True)
        self.assertEqual(set(report["packages"]), {"grpc", "google.protobuf", "typing_extensions"})


if __name__ == "__main__":
    unittest.main()
