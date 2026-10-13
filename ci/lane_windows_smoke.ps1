# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Windows worker-launch smoke (plan chunk 7 Done: "A macOS/Windows worker-launch smoke test should
# follow for cross-platform release claims"). UNVERIFIED: never run (no Windows host was available).
#
#   pwsh ci/lane_windows_smoke.ps1 -OsGeo4WRoot C:\OSGeo4W -BackendRoot ..\backend\nxmndr -WorkerBase <python3.12>
#
# 1. QGIS's own Python (OSGeo4W python-qgis*.bat) installs the host dependencies outside the
#    installation and imports the plugin's load path with nothing forbidden (static checker).
# 2. A matched worker environment (CPython 3.12, not QGIS's Python; no Windows lock exists, so
#    nxmndr's own pins) starts, answers, cancels and restarts under the runtime tests.
# A missing QGIS or worker fails the lane.
param(
  [Parameter(Mandatory = $true)] [string] $OsGeo4WRoot,
  [Parameter(Mandatory = $true)] [string] $BackendRoot,
  [Parameter(Mandatory = $true)] [string] $WorkerBase,
  [string] $Artifacts = "artifacts"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Artifacts | Out-Null
$QgisPython = Get-ChildItem "$OsGeo4WRoot\bin\python-qgis*.bat" | Select-Object -First 1
if (-not $QgisPython) { throw "no python-qgis*.bat under $OsGeo4WRoot\bin: a required lane fails without QGIS" }

$env:NXMNDR_HOST_DEPS_DIR = (Join-Path (Resolve-Path $Artifacts) "host-deps")
& $QgisPython.FullName scripts\install_host_deps.py
if ($LASTEXITCODE -ne 0) { throw "install_host_deps.py failed" }
& $QgisPython.FullName -B docs\rebuild\check_host_imports.py
if ($LASTEXITCODE -ne 0) { throw "forbidden imports on the plugin load path" }
Remove-Item Env:\NXMNDR_HOST_DEPS_DIR

& $WorkerBase -m venv "$Artifacts\harness"
& "$Artifacts\harness\Scripts\python.exe" -m pip install --disable-pip-version-check "pytest==9.0.2"
& "$Artifacts\harness\Scripts\python.exe" tst\fixtures\_harness_worker_env.py build --backend-root $BackendRoot `
  --cache "$Artifacts\worker-envs" --base-python $WorkerBase --no-lock
if ($LASTEXITCODE -ne 0) { throw "worker environment build failed" }
$env:NXMNDR_TEST_WORKER_ENV_CACHE = "$Artifacts\worker-envs"
& "$Artifacts\harness\Scripts\python.exe" -m pytest tst\unit\runtime tst\integration\test_harness_worker_env.py `
  -p no:cacheprovider -q -rfEsxX --require-prereqs --backend-root $BackendRoot `
  --junitxml "$Artifacts\junit.xml" --harness-manifest "$Artifacts\manifest.json"
exit $LASTEXITCODE
