#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# One macOS lane of the headless harness (docs/rebuild/HARNESS.md). Runs the whole plugin suite
# against one QGIS application with the matched worker environment. A required lane: a missing
# QGIS, worker environment or backend checkout FAILS it (--require-prereqs), it never skips.
#
#   ci/lane_macos.sh
#
# Environment:
#   QGIS_BIN             QGIS executable (default /Applications/QGIS.app/Contents/MacOS/QGIS).
#                        QGIS-LTR 3.40.5 is /Applications/QGIS-LTR.app/Contents/MacOS/QGIS (x86_64 only:
#                        the runner starts it under Rosetta).
#   BACKEND_ROOT         backend package directory (<nxmndr repo>/nxmndr) at the matched commit (required)
#   HARNESS_PYTHON       Python with pytest that runs the suite (default python3)
#   EXPORT_PYTHON        Python with torch, onnx, onnxscript for model artifacts (default HARNESS_PYTHON)
#   WORKER_ENV_CACHE     cache of matched worker environments (default: the harness's user cache)
#   BUILD_WORKER_ENV=1   build the matched worker environment when the cache has none (downloads wheels)
#   WORKER_BASE_PYTHON   base CPython 3.12 for that build (not QGIS's; default EXPORT_PYTHON)
#   HOST_DEPS_SOURCE     grpcio/protobuf for QGIS's Python (default: the per-user host-deps directory)
#   QGIS_PY_TAG          host-deps directory name of QGIS's Python (default cpython-312-darwin)
#   ARTIFACTS            output directory (default ./artifacts): junit.xml, manifest.json, failures/
#   PYTEST_ARGS          extra pytest arguments (for example a -k selection)
set -euo pipefail

QGIS_BIN=${QGIS_BIN:-/Applications/QGIS.app/Contents/MacOS/QGIS}
HARNESS_PYTHON=${HARNESS_PYTHON:-python3}
EXPORT_PYTHON=${EXPORT_PYTHON:-$HARNESS_PYTHON}
ARTIFACTS=$(mkdir -p "${ARTIFACTS:-artifacts}" && cd "${ARTIFACTS:-artifacts}" && pwd)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

fail() { echo "lane_macos: $*" >&2; exit 1; }
[ -x "$QGIS_BIN" ] || fail "QGIS executable not found: $QGIS_BIN (a required lane fails without QGIS)"
command -v gtimeout >/dev/null || fail "gtimeout not found (brew install coreutils)"
[ -n "${BACKEND_ROOT:-}" ] && [ -d "$BACKEND_ROOT/src/nxmndr" ] || fail "BACKEND_ROOT must name the backend package directory"

# Universal binaries run arm64; an x86_64-only bundle runs under Rosetta (the runner decides the same way).
ARCH=()
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
  case " $(lipo -archs "$HARNESS_PYTHON" 2>/dev/null || lipo -archs "$(command -v "$HARNESS_PYTHON")") " in
    *" arm64 "*) ARCH=(arch -arm64) ;;
  esac
fi

if [ -n "${WORKER_ENV_CACHE:-}" ]; then export NXMNDR_TEST_WORKER_ENV_CACHE="$WORKER_ENV_CACHE"; fi
if [ -n "${HOST_DEPS_SOURCE:-}" ]; then export NXMNDR_TEST_HOST_DEPS_SOURCE="$HOST_DEPS_SOURCE"; fi
if [ -n "${QGIS_PY_TAG:-}" ]; then export NXMNDR_TEST_QGIS_PY_TAG="$QGIS_PY_TAG"; fi
if [ "${BUILD_WORKER_ENV:-0}" = "1" ]; then
  "${ARCH[@]}" "$HARNESS_PYTHON" "$REPO/tst/fixtures/_harness_worker_env.py" build --backend-root "$BACKEND_ROOT" \
    ${WORKER_ENV_CACHE:+--cache "$WORKER_ENV_CACHE"} --base-python "${WORKER_BASE_PYTHON:-$EXPORT_PYTHON}"
fi

cd "$REPO"
# shellcheck disable=SC2086
PYTHONDONTWRITEBYTECODE=1 "${ARCH[@]}" "$HARNESS_PYTHON" -m pytest tst -p no:cacheprovider -q -rfEsxX \
  --require-prereqs \
  --qgis-bin "$QGIS_BIN" \
  --backend-root "$BACKEND_ROOT" \
  --export-python "$EXPORT_PYTHON" \
  --basetemp "$ARTIFACTS/pytest" \
  --junitxml "$ARTIFACTS/junit.xml" \
  --harness-manifest "$ARTIFACTS/manifest.json" \
  --harness-artifacts "$ARTIFACTS/failures" \
  ${PYTEST_ARGS:-}
