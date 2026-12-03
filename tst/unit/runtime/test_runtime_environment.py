# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Scrubbed worker environment: platform-aware allowlist, QGIS paths removed, no secrets.

All inputs are synthetic; no test reads or prints the real environment.
"""

import os
import stat
import sys
import tempfile
import unittest

from _runtime_support import CONTRACTS_DIR, WORKER_SRC

from nxmndr_qgis.runtime import (
    RuntimeSettings,
    WorkerLaunchError,
    build_launch_spec,
    build_worker_env,
    check_interpreter,
    compare_environments,
    environment_has_module,
    qgis_private_prefixes,
)
from nxmndr_qgis.runtime.launch import default_contracts_dir

BUNDLE = "/Applications/QGIS.app"
QGIS_MAC_ENV = {
    "PATH": f"{BUNDLE}/Contents/MacOS/bin:/usr/bin:/bin:/opt/homebrew/bin",
    "HOME": "/Users/u",
    "LANG": "en_US.UTF-8",
    "LC_ALL": "en_US.UTF-8",
    "TMPDIR": "/var/folders/x/T/",
    "PYTHONPATH": f"{BUNDLE}/Contents/Resources/python/plugins",
    "PYTHONHOME": f"{BUNDLE}/Contents/Frameworks",
    "PYTHONSTARTUP": "/Users/u/.pythonrc",
    "PYQGIS_STARTUP": "/tmp/probe.py",
    "QGIS_PREFIX_PATH": f"{BUNDLE}/Contents/MacOS",
    "QT_PLUGIN_PATH": f"{BUNDLE}/Contents/PlugIns",
    "QT_QPA_PLATFORM": "offscreen",
    "GDAL_DATA": f"{BUNDLE}/Contents/Resources/gdal",
    "PROJ_LIB": f"{BUNDLE}/Contents/Resources/proj",
    "PROJ_DATA": f"{BUNDLE}/Contents/Resources/proj",
    "DYLD_LIBRARY_PATH": f"{BUNDLE}/Contents/Frameworks",
    "DYLD_FALLBACK_LIBRARY_PATH": "/usr/lib",
    "SSL_CERT_FILE": f"{BUNDLE}/Contents/Resources/cacert.pem",
    "HF_TOKEN": "hf_test",
    "OPENAI_API_KEY": "sk-test",
    "AZURE_OPENAI_API_KEY": "az-test",
    "NXMNDR_HOST_DEPS_DIR": "/tmp/host-deps",
    "NXMNDR_PROXY_TOKEN": "t",
    "NXMNDR_STREAM_MAX_INFLIGHT": "8",
    "CUDA_VISIBLE_DEVICES": "0",
    "HF_HOME": "/Users/u/.cache/hf",
    "HTTPS_PROXY": "http://proxy:3128",
}


class EnvironmentTest(unittest.TestCase):
    def test_macos_qgis_environment_is_scrubbed(self):
        prefixes = qgis_private_prefixes(platform="darwin", sys_prefix=f"{BUNDLE}/Contents/MacOS/../Frameworks",
                                         executable=f"{BUNDLE}/Contents/MacOS/QGIS")
        self.assertEqual(prefixes, (BUNDLE,))
        result = build_worker_env(QGIS_MAC_ENV, platform="darwin", private_prefixes=prefixes)
        env = result.env
        self.assertEqual(env["PATH"], "/usr/bin:/bin:/opt/homebrew/bin")
        for name in ("HOME", "LANG", "LC_ALL", "TMPDIR", "NXMNDR_STREAM_MAX_INFLIGHT", "CUDA_VISIBLE_DEVICES",
                     "HF_HOME", "HTTPS_PROXY"):
            self.assertEqual(env[name], QGIS_MAC_ENV[name], name)
        for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYQGIS_STARTUP", "QGIS_PREFIX_PATH",
                     "QT_PLUGIN_PATH", "QT_QPA_PLATFORM", "GDAL_DATA", "PROJ_LIB", "PROJ_DATA",
                     "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "SSL_CERT_FILE", "HF_TOKEN",
                     "OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "NXMNDR_HOST_DEPS_DIR", "NXMNDR_PROXY_TOKEN"):
            self.assertNotIn(name, env, name)
            self.assertIn(name, result.dropped)
        self.assertEqual(result.filtered_path_entries, {"PATH": 1})
        report = result.report()
        self.assertNotIn("sk-test", repr(report))  # names only, never values
        self.assertNotIn("sk-test", repr(result))

    def test_linux_system_qgis_keeps_system_paths_and_cuda(self):
        prefixes = qgis_private_prefixes(platform="linux", sys_prefix="/usr", executable="/usr/bin/qgis")
        self.assertEqual(prefixes, ())
        parent = {"PATH": "/usr/local/bin:/usr/bin", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
                  "XDG_RUNTIME_DIR": "/run/user/1000", "LD_PRELOAD": "/lib/x.so", "PYTHONPATH": "/usr/share/qgis/python"}
        env = build_worker_env(parent, platform="linux", private_prefixes=prefixes).env
        self.assertEqual(env, {"PATH": "/usr/local/bin:/usr/bin", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
                               "XDG_RUNTIME_DIR": "/run/user/1000"})

    def test_linux_conda_qgis_prefix_is_filtered(self):
        conda = "/home/u/miniconda3/envs/qgis"
        prefixes = qgis_private_prefixes(platform="linux", sys_prefix=conda, executable=f"{conda}/bin/qgis")
        self.assertEqual(prefixes, (conda,))
        parent = {"PATH": f"{conda}/bin:/usr/bin", "LD_LIBRARY_PATH": f"{conda}/lib:/usr/local/cuda/lib64"}
        env = build_worker_env(parent, platform="linux", private_prefixes=prefixes).env
        self.assertEqual(env, {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"})

    def test_windows_osgeo4w_layout(self):
        root = r"C:\Program Files\QGIS 3.40.5"
        prefixes = qgis_private_prefixes(platform="win32", sys_prefix=root + r"\apps\Python312",
                                         executable=root + r"\bin\qgis-bin.exe")
        self.assertIn(root.lower(), prefixes)
        parent = {"Path": root + r"\bin;" + root + r"\apps\qgis\bin;C:\Windows\system32;C:\Windows",
                  "SystemRoot": r"C:\Windows", "USERPROFILE": r"C:\Users\u", "PYTHONHOME": root + r"\apps\Python312",
                  "GDAL_DRIVER_PATH": root + r"\apps\gdal\lib\gdalplugins", "OSGEO4W_ROOT": root,
                  "CUDA_PATH": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"}
        result = build_worker_env(parent, platform="win32", private_prefixes=prefixes)
        self.assertEqual(result.env["Path"], r"C:\Windows\system32;C:\Windows")
        self.assertEqual(result.env["SystemRoot"], r"C:\Windows")
        self.assertIn("CUDA_PATH", result.env)
        for name in ("PYTHONHOME", "GDAL_DRIVER_PATH", "OSGEO4W_ROOT"):
            self.assertNotIn(name, result.env)
        self.assertEqual(result.filtered_path_entries, {"Path": 2})


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()

    def test_interpreter_checks_are_actionable(self):
        self.assertEqual(check_interpreter("").kind, "missing_interpreter")
        self.assertIn("No worker Python is configured", check_interpreter("").message)
        self.assertIn("does not exist", check_interpreter("/nonexistent/python").message)
        plain = os.path.join(self.work, "python")
        with open(plain, "w") as handle:
            handle.write("")
        os.chmod(plain, stat.S_IRUSR | stat.S_IWUSR)
        if sys.platform != "win32":
            self.assertIn("not executable", check_interpreter(plain).message)
        self.assertIsNone(check_interpreter(sys.executable))

    def test_a_package_is_found_in_the_environment_of_the_interpreter(self):
        env = os.path.join(self.work, "env")
        python = os.path.join(env, "bin", "python")
        package = os.path.join(env, "lib", "python3.12", "site-packages", "ultralytics")
        os.makedirs(os.path.dirname(python))
        os.symlink(sys.executable, python)  # a virtual environment's python is a link to its base
        self.assertFalse(environment_has_module(python, "ultralytics"))
        os.makedirs(package)
        self.assertFalse(environment_has_module(python, "ultralytics"))  # a directory is not a package yet
        with open(os.path.join(package, "__init__.py"), "w") as handle:
            handle.write("")
        self.assertTrue(environment_has_module(python, "ultralytics"))
        self.assertFalse(environment_has_module(python, "torch"))
        # the Windows layout of a virtual environment
        windows = os.path.join(self.work, "windows")
        os.makedirs(os.path.join(windows, "Lib", "site-packages", "ultralytics"))
        with open(os.path.join(windows, "Lib", "site-packages", "ultralytics", "__init__.py"), "w") as handle:
            handle.write("")
        self.assertTrue(environment_has_module(os.path.join(windows, "Scripts", "python.exe"), "ultralytics"))
        # nothing configured, and a path that does not exist: not found, no error
        self.assertFalse(environment_has_module("", "ultralytics"))
        self.assertFalse(environment_has_module("/nonexistent/bin/python", "ultralytics"))

    def test_missing_interpreter_raises_launch_error(self):
        with self.assertRaises(WorkerLaunchError) as ctx:
            build_launch_spec(RuntimeSettings(), work_dir=self.work)
        self.assertEqual(ctx.exception.error.kind, "missing_interpreter")

    def test_installed_worker_command(self):
        settings = RuntimeSettings(worker_python=sys.executable, model_cache_dir="/cache", max_cores=2)
        # A HOME no interpreter path contains: "/h" matched /home/... and /work/harness.
        home = "/nxmndr-test-home-sentinel"
        spec, env = build_launch_spec(settings, work_dir=self.work, parent_env={"HOME": home, "PYTHONPATH": "/x"},
                                      private_prefixes=())
        self.assertEqual(spec.program, sys.executable)
        self.assertEqual(spec.args, ("-E", "-s", "-B", "-u", "-m", "nxmndr_worker", "--contracts-dir",
                                     default_contracts_dir(), "--model-cache-dir", "/cache", "--max-cores", "2"))
        self.assertEqual(spec.env, {"HOME": home})
        self.assertEqual(spec.cwd, self.work)
        self.assertEqual(os.path.realpath(default_contracts_dir()), os.path.realpath(CONTRACTS_DIR))
        self.assertNotIn(home, repr(spec))  # env values stay out of repr

    def test_source_worker_command(self):
        settings = RuntimeSettings(worker_python=sys.executable, worker_source_dir=WORKER_SRC)
        spec, _ = build_launch_spec(settings, work_dir=self.work, parent_env={}, private_prefixes=())
        self.assertEqual(spec.args[:5], ("-E", "-s", "-B", "-u", os.path.join(WORKER_SRC, "run_worker.py")))

    def test_bad_source_dir(self):
        settings = RuntimeSettings(worker_python=sys.executable, worker_source_dir=self.work)
        with self.assertRaises(WorkerLaunchError) as ctx:
            build_launch_spec(settings, work_dir=self.work, parent_env={}, private_prefixes=())
        self.assertIn("run_worker.py", ctx.exception.error.message)

    def test_settings_round_trip_through_accessors(self):
        store = {}
        RuntimeSettings(worker_python="/w/bin/python", max_cores=3).save(store.__setitem__)
        self.assertEqual(store["plugins/nxmndr/runtime/worker_python"], "/w/bin/python")
        loaded = RuntimeSettings.load(lambda key, default: store.get(key, default))
        self.assertEqual(loaded, RuntimeSettings(worker_python="/w/bin/python", max_cores=3))
        garbage = RuntimeSettings.load(lambda key, default: {"plugins/nxmndr/runtime/max_cores": "x"}.get(key, default))
        self.assertEqual(garbage.max_cores, 0)



class DiagnosticsTest(unittest.TestCase):
    QGIS = {"sys_prefix": "/Applications/QGIS.app/Contents/Frameworks", "numpy_version": "1.26.4",
            "numpy_path": "/Applications/QGIS.app/Contents/Frameworks/lib/python3.12/site-packages/numpy",
            "sys_path": ["/Applications/QGIS.app/Contents/Frameworks/lib/python3.12",
                         "/Applications/QGIS.app/Contents/Frameworks/lib/python3.12/site-packages"]}
    WORKER = {"sys_prefix": "/envs/worker", "numpy_version": "2.4.3",
              "numpy_path": "/envs/worker/lib/python3.12/site-packages/numpy",
              "sys_path": ["/base/lib/python3.12", "/envs/worker/lib/python3.12/site-packages"]}

    def test_qgis_and_worker_share_nothing(self):
        report = compare_environments(self.QGIS, self.WORKER)
        self.assertTrue(report["isolated"])
        self.assertEqual(report["shared_import_paths"], [])
        self.assertTrue(report["numpy_version_differs"])

    def test_sibling_venvs_share_only_the_stdlib(self):
        other = {"sys_prefix": "/envs/other", "numpy_version": "2.4.3",
                 "numpy_path": "/envs/other/lib/python3.12/site-packages/numpy",
                 "sys_path": ["/base/lib/python3.12", "/envs/other/lib/python3.12/site-packages"]}
        report = compare_environments(other, self.WORKER)
        self.assertTrue(report["isolated"])
        self.assertEqual(report["shared_import_paths"], ["/base/lib/python3.12"])
        self.assertFalse(report["numpy_version_differs"])

    def test_same_environment_is_not_isolated(self):
        report = compare_environments(self.WORKER, dict(self.WORKER))
        self.assertFalse(report["isolated"])
        self.assertEqual(report["shared_site_packages"], ["/envs/worker/lib/python3.12/site-packages"])


if __name__ == "__main__":
    unittest.main()
