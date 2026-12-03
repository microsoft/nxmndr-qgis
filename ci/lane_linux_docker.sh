#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# The Linux lanes of the headless harness, run INSIDE a qgis/qgis container.
# This script is the one definition of what a Linux lane does; .github/workflows/qgis-headless.yml only
# pulls the pinned image, starts one container and runs one stage per step, so a failure names its stage.
# Locally (Docker; each image is several GB):
#
#   docker run --rm --init -v "$PWD:/work" -w /work/plugin -e BACKEND_ROOT=/work/backend/nxmndr \
#     qgis/qgis@sha256:<digest> bash ci/lane_linux_docker.sh all        # $PWD holds plugin/ and backend/
#
# Stages, in the order `all` runs them:
#   facts       (a) what the image ships: ci/linux/facts.py -> $ARTIFACTS/facts.{json,md}
#   hostdeps    (b) scripts/install_host_deps.py with the image's python3 (QGIS's Python) into
#                   $LANE_DIR/host-deps/<cache tag>: grpcio, protobuf, typing-extensions, and nxmndr-wire
#                   built from BACKEND_ROOT (scripts/refresh_wire_wheel.py --no-write, with the
#                   setuptools that script pins), passed as --wire-wheel: the installer's sha256 check
#                   then proves the published release asset reproducible from that commit
#   harness         the pytest interpreter: a venv of the image's python3 made by worker/install_worker_env.py
#                   from this lane's lock, plus the backend dev extra's pytest and ONNX export pins and the
#                   setuptools that scripts/refresh_wire_wheel.py pins (tst/release rebuilds the wire wheel)
#   worker      (e) the matched worker environment: tst/fixtures/_harness_worker_env.py build (backend
#                   commit via git archive, this lane's lock, base /usr/bin/python3), cached in $CACHE
#   boot        (c) the harness smoke subset in real QGIS, offscreen: isolated profiles, no startup
#                   network, the import firewall on the plugin load path and a tiled run, the wire
#                   client inside QGIS against the matched worker (origins in the host-deps directory)
#   unit        (d) tst/unit/{contracts,runtime,qt}: contracts, runtime against the real service, and the
#                   Qt/QGIS cases in QGIS's Python
#   runtime-qt  (e) tst/unit/runtime/test_runtime_qt under the image's python3: QProcess transport and
#                   the real nxmndr service
#   full            the whole suite, --require-prereqs, QGIS under Xvfb (HARNESS_DISPLAY=xvfb: the runner
#                   starts and reaps its own server; Xvfb serves widgets and canvas rendering)
#   lock            freeze $ARTIFACTS/locks/<lane>.txt from the worker manifest in this image
#                   (worker/install_worker_env.py --no-lock with the PyTorch CPU index, then
#                   worker/freeze_lock.py); the workflow's worker-locks job runs it when a lock is
#                   missing or stale (worker/freeze_lock.py --check)
#
# Every pytest stage is a required lane: --require-prereqs, so a missing QGIS, worker environment or
# backend fails it. Environment: BACKEND_ROOT (backend package directory, a git checkout with full
# history; required by every stage but facts), ARTIFACTS (default /work/artifacts), CACHE (pip cache and worker
# environments, default /work/.cache), LANE_DIR (everything else, default /work/lane), HARNESS_DISPLAY
# (full stage, default xvfb), PYTEST_ARGS (extra pytest arguments for boot, unit and full).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
ARTIFACTS=${ARTIFACTS:-/work/artifacts}
CACHE=${CACHE:-/work/.cache}
LANE_DIR=${LANE_DIR:-/work/lane}
mkdir -p "$ARTIFACTS" "$CACHE" "$LANE_DIR"

fail() { echo "lane_linux: $*" >&2; exit 1; }
QGIS_PY=/usr/bin/python3  # QGIS's Python on Linux is the system python3 (3.12 on ltr-noble, 3.13 on trixie)
QGIS_BIN=$(command -v qgis || true)
[ -n "$QGIS_BIN" ] || fail "no qgis on PATH (a required lane fails without QGIS)"
command -v ps >/dev/null || fail "ps (procps) missing: the stray-process check needs it"
TAG=$("$QGIS_PY" -c 'import sys; print(f"{sys.implementation.cache_tag}-{sys.platform}")')
# The lock's lane name, from the installer's own rule (linux-x86_64-cp312, linux-x86_64-cp313).
LANE=$("$QGIS_PY" -c '
import platform, sys
sys.path.insert(0, "worker")
import install_worker_env as w
print(w.lane_name({"platform": sys.platform, "machine": platform.machine().lower(), "version": list(sys.version_info[:3])}))')
LOCK="worker/locks/$LANE.txt"
HOST_DEPS="$LANE_DIR/host-deps/$TAG"
VENV="$LANE_DIR/venv"
WORKER_ENVS="$CACHE/worker-envs"
export PIP_CACHE_DIR="$CACHE/pip" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
# The checkouts belong to the runner user and the container runs as root: git refuses them ("dubious
# ownership") unless trusted. Environment-only configuration (git >= 2.31), never a written gitconfig.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'

need_backend() { [ -d "${BACKEND_ROOT:-}/src/nxmndr" ] || fail "BACKEND_ROOT must name the backend package directory"; }
need_lock() {
  [ -f "$LOCK" ] || fail "no $LOCK: the pytest interpreter and the worker are built from this lane's lock \
(the workflow's worker-locks job freezes one: ci/lane_linux_docker.sh lock)"
}

pytest_run() {  # NAME PYTEST-ARGS...: the harness's pytest entry point, as a required lane
  local name=$1
  shift
  need_backend
  [ -x "$VENV/bin/python" ] || fail "stage 'harness' has not built $VENV"
  mkdir -p "$LANE_DIR/pytest"  # pytest creates --basetemp itself but not its parent
  # Without the image's PYTHONPATH: like the macOS dev venv, the pytest interpreter must not see qgis;
  # tests that need QGIS start QGIS or its Python themselves.
  # shellcheck disable=SC2086
  env -u PYTHONPATH \
    NXMNDR_TEST_WORKER_ENV_CACHE="$WORKER_ENVS" \
    NXMNDR_TEST_HOST_DEPS_SOURCE="$HOST_DEPS" \
    NXMNDR_TEST_QGIS_PY_TAG="$TAG" \
    "$VENV/bin/python" -m pytest -p no:cacheprovider -q -rfEsxX --require-prereqs \
      --qgis-bin "$QGIS_BIN" \
      --backend-root "$BACKEND_ROOT" \
      --export-python "$VENV/bin/python" \
      --basetemp "$LANE_DIR/pytest/$name" \
      --junitxml "$ARTIFACTS/junit-$name.xml" \
      --harness-manifest "$ARTIFACTS/manifest-$name.json" \
      --harness-artifacts "$ARTIFACTS/failures-$name" \
      "$@" ${PYTEST_ARGS:-}
}

stage_facts() {
  "$QGIS_PY" ci/linux/facts.py "$ARTIFACTS/facts.json" > "$ARTIFACTS/facts.md"
  cat "$ARTIFACTS/facts.md"
}

stage_hostdeps() {
  need_backend
  # The wire wheel's builder: a throwaway venv with exactly the setuptools refresh_wire_wheel.py pins
  # (another version writes other wheel metadata, so another sha256).
  local builder="$LANE_DIR/wire-builder" setuptools wheel
  setuptools=$("$QGIS_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import refresh_wire_wheel as w; print(w.BUILDER_SETUPTOOLS)" scripts)
  rm -rf "$builder" "$LANE_DIR/wire"
  "$QGIS_PY" -m venv "$builder"
  "$builder/bin/python" -m pip install -q "setuptools==$setuptools"
  "$QGIS_PY" scripts/refresh_wire_wheel.py --backend "$BACKEND_ROOT" --ref HEAD --python "$builder/bin/python" \
    --out "$LANE_DIR/wire" --no-write
  wheel=$(cd "$LANE_DIR/wire" && ls nxmndr_wire-*.whl)
  # QGIS's own pip, --target outside the image's Python; PEP 668 exempts --target. The installer's
  # probe names the grpc/protobuf copies that actually load (the Linux shadowing risk).
  NXMNDR_HOST_DEPS_DIR="$HOST_DEPS" "$QGIS_PY" scripts/install_host_deps.py --wire-wheel "$LANE_DIR/wire/$wheel" 2>&1 \
    | tee "$ARTIFACTS/host-deps.log"
}

stage_harness() {
  need_backend
  need_lock
  rm -rf "$VENV"
  "$QGIS_PY" worker/install_worker_env.py --python "$QGIS_PY" --nxmndr "$BACKEND_ROOT" --venv "$VENV"
  # pytest and the ONNX export pins from the matched backend's dev extra (what export() needs).
  local pins
  pins=$("$QGIS_PY" -c '
import sys, tomllib
with open(sys.argv[1], "rb") as fh:
    dev = tomllib.load(fh)["project"]["optional-dependencies"]["dev"]
print(" ".join(r for r in dev if r.split("==")[0] in ("pytest", "onnxscript", "onnx-ir", "onnx")))' "$BACKEND_ROOT/pyproject.toml")
  [ -n "$pins" ] || fail "no pytest/onnx pins in $BACKEND_ROOT/pyproject.toml [project.optional-dependencies] dev"
  # The wire wheel's builder version too: tst/release rebuilds the recorded wheel with this interpreter and
  # skips with another setuptools, and the lock pins whichever version pip resolved when it was frozen.
  local setuptools
  setuptools=$("$QGIS_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import refresh_wire_wheel as w; print(w.BUILDER_SETUPTOOLS)" scripts)
  # shellcheck disable=SC2086
  "$VENV/bin/python" -E -s -m pip install $pins "setuptools==$setuptools"
}

stage_worker() {
  need_backend
  need_lock
  local out="$ARTIFACTS/worker-env.json"
  if ! "$QGIS_PY" tst/fixtures/_harness_worker_env.py build --backend-root "$BACKEND_ROOT" --cache "$WORKER_ENVS" \
      --base-python "$QGIS_PY"; then
    for log in "$WORKER_ENVS"/*/build.log; do [ -f "$log" ] && { echo "--- $log"; tail -n 60 "$log"; }; done
    fail "the matched worker environment did not build"
  fi
  "$QGIS_PY" tst/fixtures/_harness_worker_env.py show --backend-root "$BACKEND_ROOT" --cache "$WORKER_ENVS" > "$out"
  local python
  python=$("$QGIS_PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["worker_python"])' "$out")
  "$python" -E -s -c 'import numpy, torch, grpc, nxmndr; print("worker: numpy", numpy.__version__, "torch", torch.__version__, "grpc", grpc.__version__, "nxmndr", nxmndr.__version__)'
}

stage_boot() {
  HARNESS_DISPLAY=offscreen pytest_run boot \
    tst/integration/test_harness_profiles.py \
    tst/integration/test_harness_headless.py \
    tst/integration/test_harness_import_firewall.py \
    tst/integration/test_harness_wire_client.py
}

stage_unit() {
  pytest_run unit tst/unit/contracts tst/unit/runtime tst/unit/qt
}

stage_runtime_qt() {
  need_backend
  # test_runtime_qt needs qgis.PyQt in its interpreter: unittest under QGIS's own Python (the image's
  # python3 with the image's PYTHONPATH), the matched worker as the real service.
  local python
  python=$("$QGIS_PY" tst/fixtures/_harness_worker_env.py show --backend-root "$BACKEND_ROOT" --cache "$WORKER_ENVS" \
    | "$QGIS_PY" -c 'import json, sys; print(json.load(sys.stdin)["worker_python"])') \
    || fail "no matched worker environment (run stage 'worker' first)"
  (cd tst/unit/runtime && NXMNDR_TEST_WORKER_PYTHON="$python" "$QGIS_PY" -B -m unittest -v test_runtime_qt) \
    2>&1 | tee "$ARTIFACTS/runtime-qt.log"
  grep -qE "^Ran [1-9][0-9]* tests?" "$ARTIFACTS/runtime-qt.log" || fail "test_runtime_qt ran no test"
}

stage_full() {
  HARNESS_DISPLAY=${HARNESS_DISPLAY:-xvfb} pytest_run full tst
}

stage_lock() {
  need_backend
  # PyTorch's CPU-only wheels come from its CPU index (the constant in worker/install_worker_env.py).
  local index lock="$ARTIFACTS/locks/$LANE.txt"
  index=$(sed -n 's/^TORCH_CPU_INDEX = "\(.*\)"$/\1/p' worker/install_worker_env.py)
  [ -n "$index" ] || fail "TORCH_CPU_INDEX not found in worker/install_worker_env.py"
  rm -rf "$LANE_DIR/lockenv"
  PIP_EXTRA_INDEX_URL="$index" "$QGIS_PY" worker/install_worker_env.py --python "$QGIS_PY" --nxmndr "$BACKEND_ROOT" \
    --venv "$LANE_DIR/lockenv" --no-lock
  mkdir -p "$(dirname "$lock")"
  "$LANE_DIR/lockenv/bin/python" -E -s worker/freeze_lock.py > "$lock"
  cat "$lock"
  # CUDA runtime wheels (nvidia-*-cu12/13, triton) come only with a CUDA torch build.
  if grep -qiE '^(nvidia-[a-z0-9-]+-cu[0-9]+|triton)==' "$lock"; then fail "CUDA packages in the lock: the CPU index was not used"; fi
  grep -qE '^torch==[^ ]+\+cpu$' "$lock" || fail "the lock pins no torch CPU build"
}

[ $# -gt 0 ] || fail "usage: $0 STAGE... (facts hostdeps harness worker boot unit runtime-qt full lock, or all)"
[ "$*" = all ] && set -- facts hostdeps harness worker boot unit runtime-qt full
for stage in "$@"; do
  echo "=== lane_linux: stage $stage ($LANE, QGIS python $TAG)"
  case "$stage" in
    facts) stage_facts ;;
    hostdeps) stage_hostdeps ;;
    harness) stage_harness ;;
    worker) stage_worker ;;
    boot) stage_boot ;;
    unit) stage_unit ;;
    runtime-qt) stage_runtime_qt ;;
    full) stage_full ;;
    lock) stage_lock ;;
    *) fail "unknown stage $stage" ;;
  esac
done
