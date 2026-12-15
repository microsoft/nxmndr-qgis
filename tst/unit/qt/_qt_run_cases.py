# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run one ``_qt_case_*`` unittest module in QGIS's own Python and report the counts.

Usage: python _qt_run_cases.py MODULE. Prints the unittest verbose output on stderr and
one RESULT_MARK line (see _qt_support) with ``ran``, ``failures``, ``errors``, ``skipped``
and the failing test ids; exits with ``os._exit`` so QGIS teardown at interpreter exit
cannot change the status.
"""

import importlib
import os
import sys
import unittest

from _qt_support import emit_result


def main(name):
    module = importlib.import_module(name)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
    emit_result(
        {
            "module": name,
            "ran": result.testsRun,
            "failures": [t.id() for t, _ in result.failures],
            "errors": [t.id() for t, _ in result.errors],
            "skipped": [t.id() for t, _ in result.skipped],
            "ok": result.wasSuccessful(),
        }
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    code = 2
    try:
        code = main(sys.argv[1])
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
