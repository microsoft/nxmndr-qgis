# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Run the worker from this source directory (development).

Run as a script, this file's directory is the first ``sys.path`` entry, so
``nxmndr_worker`` resolves from here. The plugin uses it when Settings > Runtime >
Worker source directory points at this directory; otherwise it runs the installed
package with ``-m nxmndr_worker``.
"""

import sys

from nxmndr_worker.main import main

if __name__ == "__main__":
    sys.exit(main())
